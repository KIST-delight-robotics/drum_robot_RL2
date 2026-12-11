"""
스틱 타격 판정 (악보와 무관): 물리 스텝별 접촉력 -> 손별·드럼별 정상 타격 / 잘못된 접촉 / 얹어 두기 + 접촉 직전 상태
결과 StickHits 는 ScoreMatcher (채점), 보상, 화면 표시가 읽음
"""

from __future__ import annotations

from dataclasses import dataclass

import torch    # pyright: ignore[reportMissingImports]


@dataclass
class StickHits:
    hit_per_arm: torch.Tensor   # (N, 2, M) bool   정상 타격 = 접촉이 새로 시작됐고 위에서 친 것 (손별)
    bad_per_arm: torch.Tensor   # (N, 2, M) bool   잘못된 접촉 = 접촉이 새로 시작됐지만 밑면·옆면 (손별)
    bad_contact: torch.Tensor   # (N, M)    bool   잘못된 접촉 (손 구분 없음)
    press: torch.Tensor         # (N, 2, M) float  얹어 두기: 연속 접촉이 press_grace_s 를 넘은 물리 스텝 비율 (0~1)
    hit_time: torch.Tensor      # (N, 2, M) float  타격 시각 [스텝, 연속값] = 접촉이 시작된 물리 스텝 구간의 가운데
    impact_speed: torch.Tensor  # (N, 2, M) float  내려치는 속도 [m/s] (접촉 시작 직전 스틱 끝 수직 속도, 아래 +, 정상 타격 아니면 0)
    wrist_vel: torch.Tensor     # (N, 2, M) float  접촉 시작 직전 손목 각속도 [rad/s] (내려치는 방향 +, 정상 타격 아니면 0)
    hit_xy: torch.Tensor        # (N, 2, M, 2) float  접촉이 시작된 물리 스텝이 끝난 뒤 스틱 끝 xy [m] (env 좌표, 정상 타격일 때만 의미)
    wrist_hist: torch.Tensor    # (N, 2, H) float  손목 각도 기록 [rad], 물리 스텝 단위, 시간 순 (마지막 D 칸 = 이번 정책 스텝)
    onset_idx: torch.Tensor     # (N, 2, M) long   접촉이 시작된 물리 스텝의 wrist_hist 위치 (그 칸 = 접촉 직전 손목 각도)


@dataclass
class StickHitCfg:
    contact_force_eps: float = 1e-3     # 이보다 크면 접촉 중 [N]
    # 정상 타격 = 위에서 친 것 (아니면 잘못된 접촉: 밑면·옆면 -> 채점 안 함)
    min_up_ratio: float = 0.5           # 위에서 침: 스틱이 받은 힘의 z / 크기 (0.5 = 수직에서 60° 이내)
    # 얹어 두기: 같은 드럼에 연속으로 이 시간보다 오래 닿아 있으면 "대고 있음" (정상 타격의 짧은 접촉·튕김 재접촉은 통과)
    press_grace_s: float = 0.02         # [s] 물리 스텝 4개


class StickHitDetector:
    def __init__(self, cfg: StickHitCfg, num_envs: int, num_drums: int, num_substeps: int, step_dt: float,
                 wrist_hist_s: float, device):
        # wrist_hist_s: 손목 각도 기록 길이 [s] (ScoreMatcher 가 내려친 폭을 볼 때 이만큼 거슬러 올라감)
        N, M, D = num_envs, num_drums, num_substeps
        self.cfg = cfg
        self.step_dt = step_dt
        self.dt_phys = step_dt / D                                                         # 물리 스텝 [s]
        H = round(wrist_hist_s / self.dt_phys) + D
        self.prev_contact = torch.zeros((N, 2, M), device=device, dtype=torch.bool)       # 직전 물리 스텝 접촉 상태
        self.contact_time = torch.zeros((N, 2, M), device=device, dtype=torch.float32)    # 손별·드럼별 연속 접촉 시간 [s] (얹어 두기 판정)
        self.wrist_hist = torch.zeros((N, H, 2), device=device)                           # 손목 각도 기록 [rad], 물리 스텝 단위, 시간 순
        self.wrist_fresh = torch.ones(N, device=device, dtype=torch.bool)                 # 리셋 직후 -> 다음 step 에서 기록을 그 첫 각도로 채움 (폭 0에서 시작)

    def reset(self, env_ids: torch.Tensor):
        self.prev_contact[env_ids] = False
        self.contact_time[env_ids] = 0.0
        self.wrist_fresh[env_ids] = True

    def step(self, contact_force: torch.Tensor, tip_vz_pre: torch.Tensor, tip_xy: torch.Tensor, wrist_vel_pre: torch.Tensor,
             wrist_pos_pre: torch.Tensor, steps: torch.Tensor) -> StickHits:
        # contact_force: (N, D, 2, M, 3) 물리 스텝별 스틱이 드럼에서 받은 힘 벡터 [N], 시간 순 (0이 가장 이른 물리 스텝)
        # tip_vz_pre:    (N, D, 2) 물리 스텝별 그 물리 스텝 직전 스틱 끝 수직 속도 [m/s]
        # tip_xy:        (N, D, 2, 2) 물리 스텝별 그 물리 스텝이 끝난 뒤 스틱 끝 xy [m] (env 좌표)
        # wrist_vel_pre: (N, D, 2) 물리 스텝별 그 물리 스텝 직전 손목 각속도 [rad/s], 내려치는 방향 +
        # wrist_pos_pre: (N, D, 2) 물리 스텝별 그 물리 스텝 직전 손목 각도 [rad], 로봇 좌표계 드는 쪽 +
        # steps:         (N,) 현재 스텝. 이번 정책 스텝 구간 = (steps - 1, steps]
        N, D, _, M = contact_force.shape[:4]

        # ---- 타격 순간: 물리 스텝 단위로 접촉이 새로 시작된 순간 ----
        f_norm = contact_force.norm(dim=-1)                                     # (N, D, 2, M)
        c = f_norm > self.cfg.contact_force_eps
        prev = torch.cat([self.prev_contact.unsqueeze(1), c[:, :-1]], dim=1)   # 각 물리 스텝의 직전 접촉 상태
        onset = c & ~prev                                                       # 이 물리 스텝에 접촉 시작
        peak_force = f_norm.amax(dim=1)                                         # (N, 2, M)
        hit_any = onset.any(dim=1)                                              # (N, 2, M) 정상·잘못된 접촉 모두
        first = torch.argmax(onset.int(), dim=1)                                # 처음 접촉이 시작된 물리 스텝
        self.prev_contact.copy_(c[:, -1])                                          # 마지막 물리 스텝 접촉 상태

        # ---- 얹어 두기: 물리 스텝마다 연속 접촉 시간 누적 (떨어지면 0) -> press_grace_s 를 넘은 물리 스텝 비율 ----
        over = torch.zeros_like(c)                                              # (N, D, 2, M) 이 물리 스텝에 대고 있음
        for d in range(D):
            torch.where(c[:, d], self.contact_time + self.dt_phys, torch.zeros_like(self.contact_time), out=self.contact_time)
            over[:, d] = self.contact_time > self.cfg.press_grace_s
        press = over.float().mean(dim=1)                                        # (N, 2, M) 0~1

        # ---- 정상 타격 = 위에서 친 것. 아니면 잘못된 접촉 ----
        k = f_norm.argmax(dim=1, keepdim=True).unsqueeze(-1).expand(-1, -1, -1, -1, 3)
        f_peak = contact_force.gather(1, k).squeeze(1)                          # (N, 2, M, 3) 최대 힘이 난 물리 스텝의 힘
        from_above = f_peak[..., 2] >= self.cfg.min_up_ratio * peak_force       # 드럼이 스틱을 위로 밀어냄
        hit_per_arm = hit_any & from_above                                      # (N, 2, M)
        bad_per_arm = hit_any & ~from_above                                     # (N, 2, M)

        # ---- 접촉 시작 직전 상태 (정상 타격 아니면 0) ----
        vz = tip_vz_pre[:, :, :, None].expand(-1, -1, -1, M)                    # (N, D, 2, M)
        impact_speed = -vz.gather(1, first.unsqueeze(1)).squeeze(1) * hit_per_arm   # 아래 + [m/s]
        wv = wrist_vel_pre[:, :, :, None].expand(-1, -1, -1, M)
        wrist_vel = wv.gather(1, first.unsqueeze(1)).squeeze(1) * hit_per_arm   # 내려치는 방향 + [rad/s]
        hit_xy = tip_xy[:, :, :, None].expand(-1, -1, -1, M, -1).gather(1, first[:, None, :, :, None].expand(-1, -1, -1, -1, 2)).squeeze(1)   # (N, 2, M, 2)

        # 손목 각도 기록: 물리 스텝 단위로 뒤에 붙임 -> 이번 정책 스텝의 D개 = 마지막 [H-D, H)
        H = self.wrist_hist.shape[1]
        fresh = self.wrist_fresh
        hist = torch.where(fresh[:, None, None], wrist_pos_pre[:, :1].expand(-1, H, -1), self.wrist_hist)   # 리셋 직후: 첫 각도로 채움 (폭 0)
        self.wrist_fresh[:] = False
        self.wrist_hist.copy_(torch.cat([hist[:, D:], wrist_pos_pre], dim=1))   # 버퍼 주소 유지 (CUDA Graph 대비)

        # 타격 시각 [스텝, 연속값] = 접촉이 시작된 물리 스텝 구간의 가운데 (D=3 이면 steps - 5/6, -1/2, -1/6)
        hit_time = (steps - 1).view(N, 1, 1).float() + (first.float() + 0.5) / D

        return StickHits(
            hit_per_arm=hit_per_arm,
            bad_per_arm=bad_per_arm,
            bad_contact=bad_per_arm.any(dim=1),
            press=press,
            hit_time=hit_time,
            impact_speed=impact_speed,
            wrist_vel=wrist_vel,
            hit_xy=hit_xy,
            wrist_hist=self.wrist_hist.permute(0, 2, 1),                        # (N, 2, H)
            onset_idx=H - D + first,
        )

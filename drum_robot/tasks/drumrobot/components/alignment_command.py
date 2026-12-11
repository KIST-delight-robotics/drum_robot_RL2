"""
정렬 목표 (Isaac Lab 의 Command 역할): 정책이 따라갈 허리·어깨 yaw 기준을 매 스텝 만듦
보상 (reward.py AlignmentReward, 속도 비용) 과 관측이 AlignmentTarget 을 읽기만 함

  손별 목표 드럼 = 스티킹 플래너가 배정한 그 손의 다음 음표 (배정 없으면 그 손이 직전에 친 드럼)
      직전 드럼은 가상 타격(음표 시각에 담당 손이 쳤다고 간주)으로 갱신 (NoteAssigner.virtual_hits)
  목표 허리 θ0* = (오른손 드럼, 왼손 드럼) 쌍에서 식 (6) L = w1·cos(q1 + q2) + w2·cos(2π(q0 - q0,min) / (q0,max - q0,min)) 최소
      후보 허리 = 방향 가능 (q1, q2 관절 범위 안) ∩ 두 손 다 어깨 -> 드럼 거리 ≤ d_th, q0,min ~ q0,max = 그 범위의 양 끝
      이전 목표 허리가 새 쌍의 후보 허리 안이면 θ0* 유지 (도달 가능하면 허리를 움직이지 않음)
      θ1* = atan2(y1 - l·sin q0, x1 - l·cos q0) - q0      오른손 목표 드럼 (x1, y1)
      θ2* = atan2(y2 + l·sin q0, x2 + l·cos q0) - q0      왼손 목표 드럼 (x2, y2)
  기준 궤적 (보상·관측이 따라가는 값)
      허리 θ0_d   : θ0*가 바뀌면 직전 θ0_d 에서 θ0* 로 최소 저크, 이동 시간 D = 바뀐 순간 그 손 다음 음표까지 남은 시간
      어깨 yaw θk_d: 그 손 목표 드럼이 바뀌면 직전 θk_d 에서 θk*(실제 허리 q0 기준) 로 최소 저크, 속도는 θk_d 스텝 차분
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch    # pyright: ignore[reportMissingImports]

from ..specs import RobotSpec


@dataclass
class AlignmentTarget:
    arm_drum: torch.Tensor       # (N, 2) long  손별 목표 드럼 [왼손, 오른손]
    target_waist: torch.Tensor   # (N,)         목표 허리 θ0* [rad]
    waist_ref: torch.Tensor      # (N,)         허리 기준 θ0_d [rad]
    waist_vel_ref: torch.Tensor  # (N,)         허리 기준 속도 θ̇0_d [rad/s]
    yaw_ref: torch.Tensor        # (N, 2)       어깨 yaw 기준 θk_d [rad] [오른, 왼]
    yaw_vel_ref: torch.Tensor    # (N, 2)       어깨 yaw 기준 속도 θ̇k_d [rad/s] [오른, 왼]
    t: torch.Tensor              # (N,)         가장 가까운 배정 음표까지 남은 시간 (0~1, 없으면 1, 보상 시간 가중)


@dataclass
class AlignmentCommandCfg:
    w1: float = 2.0                 # 식 (6) 첫째 항: 양 어깨 yaw 합이 180°에 가깝게
    w2: float = 1.0                 # 식 (6) 둘째 항: 허리가 범위 가운데에 가깝게
    waist_step_deg: float = 0.5     # 허리 샘플링 간격 [deg]
    reach_ratio: float = 0.85       # 거리 문턱 d_th = reach_ratio × 팔 최대 길이 (상완 + 하완 + 스틱)


class AlignmentCommand:
    def __init__(self, cfg: AlignmentCommandCfg, joint_names: list, num_envs: int, num_drums: int,
                 step_dt: float, max_lookahead_step: int, shoulder_z: float, device):
        self.device = device
        self.cfg = cfg

        spec = RobotSpec()
        self.l = spec.part_length.waist / 2                     # 허리 축 -> 어깨 [m]
        pl = spec.part_length
        self.d_th = cfg.reach_ratio * (pl.upper_arm + pl.lower_arm + pl.stick)     # d_threshold = 팔 최대 길이 × 비율
        self.z_s = shoulder_z                                   # 어깨 높이 [m] (env 좌표, 어깨 pitch 관절)
        self.r_lim = spec.joint_limit["right_shoulder_1"]       # 오른쪽 어깨 yaw 제한 [rad]
        self.l_lim = spec.joint_limit["left_shoulder_1"]        # 왼쪽 어깨 yaw 제한 [rad]
        w_lo, w_hi = spec.joint_limit["waist_joint"]
        G = round((w_hi - w_lo) / math.radians(cfg.waist_step_deg)) + 1 # 허리 갯수
        self.waist_grid = torch.linspace(w_lo, w_hi, G, device=device)     # (G,)

        # ctrl 관절 순서에서의 인덱스
        self.j_waist = joint_names.index("waist_joint")
        self.j_r = joint_names.index("right_shoulder_1")
        self.j_l = joint_names.index("left_shoulder_1")
        self.j_yaw = torch.tensor([self.j_r, self.j_l], device=device)   # 어깨 yaw [오른, 왼], # GPU 인덱스 (list 로 인덱싱하면 호출마다 CPU->GPU 복사 = 동기화)

        N, M = num_envs, num_drums
        self.M = M
        self.pair_waist = torch.zeros((N, M, M), device=device)                     # [env, 오른손 드럼 i, 왼손 드럼 j] -> θ0*
        self.pair_cost = torch.full((N, M, M), float("inf"), device=device)         # -> 고른 허리의 점수 (방향부터 불가면 inf)
        self.prev_drum = torch.zeros((N, 2), device=device, dtype=torch.long)       # 손별 직전 드럼 [왼손, 오른손] -> 드럼이 배정이 되지 않으면 직전 드럼으로 목표 유지
        self.target_r = torch.zeros(N, device=device, dtype=torch.long)             # 현재 목표 드럼 (오른손)
        self.target_l = torch.zeros(N, device=device, dtype=torch.long)             # 현재 목표 드럼 (왼손)
        self.target_waist = torch.zeros(N, device=device)                           # 현재 목표 허리 θ0*
        self.t = torch.ones(N, device=device)                                       # 가장 가까운 배정 음표까지 남은 시간 (보상 시간 가중)
        self.env_arange = torch.arange(N, device=device)

        # 허리 기준 궤적: θ0*가 바뀌면 직전 θ0_d 에서 θ0* 로 최소 저크 (이동 시간 D)
        self.step_dt = step_dt                                                      # 정책 스텝 [s] (15 ms)
        self.horizon_s = (max_lookahead_step - 1) * step_dt                         # 남은 시간 1.0의 길이 [s] (65칸 × 15 ms = 0.975 s)
        self.waist_s = torch.zeros(N, device=device)                                # s: θ0*가 바뀐 뒤 지난 시간 [s]
        self.waist_D = torch.full((N,), self.horizon_s, device=device)              # D: θ0*가 바뀐 순간 다음 음표까지 남은 시간 [s]
        self.waist_new = torch.ones(N, device=device, dtype=torch.bool)             # 리셋 직후 첫 스텝을 θ0* 바뀜으로 셈
        self.ref_waist = torch.zeros(N, device=device)                              # θ0_d
        self.ref_from = torch.zeros(N, device=device)                               # θ_from: θ0*가 바뀐 순간의 θ0_d
        self.ref_vel = torch.zeros(N, device=device)                                # θ̇0_d [rad/s]

        # 어깨 yaw 기준 궤적 (손별 [오른, 왼])
        self.yaw_s = torch.zeros((N, 2), device=device)                             # 그 손 목표 드럼이 바뀐 뒤 지난 시간 [s]
        self.yaw_D = torch.full((N, 2), self.horizon_s, device=device)              # 바뀐 순간 그 손 다음 음표까지 남은 시간 [s]
        self.yaw_new = torch.ones(N, device=device, dtype=torch.bool)               # 리셋 직후 첫 스텝을 목표 드럼 바뀜으로 셈
        self.ref_yaw = torch.zeros((N, 2), device=device)                           # θk_d
        self.ref_yaw_from = torch.zeros((N, 2), device=device)                      # 그 손 목표 드럼이 바뀐 순간의 θk_d
        self.ref_yaw_vel = torch.zeros((N, 2), device=device)                       # θ̇k_d [rad/s] = (이번 θk_d − 직전 θk_d) / step_dt

    def target(self) -> AlignmentTarget:
        # 지금 목표 (관측은 리셋 뒤에도 이걸 다시 읽음: 리셋이 일부 env 값을 제자리에서 바꾸므로)
        return AlignmentTarget(
            arm_drum=torch.stack([self.target_l, self.target_r], dim=1),
            target_waist=self.target_waist,
            waist_ref=self.ref_waist,
            waist_vel_ref=self.ref_vel,
            yaw_ref=self.ref_yaw,
            yaw_vel_ref=self.ref_yaw_vel,
            t=self.t,
        )

    def reset(self, env_ids: torch.Tensor, hit_pos: torch.Tensor, init_drum: torch.Tensor, init_yaw: torch.Tensor):
        # hit_pos:   (N, 2, M, 3) 손별 타격점 [왼손, 오른손] 환경 좌표 (x, y는 IK 좌표와 같음)
        # init_drum: (n, 2) 시작 자세 드럼 [왼손, 오른손]
        # init_yaw:  (n, 2) 시작 어깨 yaw [오른, 왼] = 첫 θk_d
        p = hit_pos[env_ids]                 # (n, 2, M, 3) 높이차까지 쓰므로 x, y, z
        for i in range(self.M):             # 오른손 드럼
            for j in range(self.M):         # 왼손 드럼
                waist, cost = self._solve_waist(p[:, 1, i], p[:, 0, j])
                self.pair_waist[env_ids, i, j] = waist
                self.pair_cost[env_ids, i, j] = cost

        self.prev_drum[env_ids] = init_drum
        self.target_l[env_ids] = init_drum[:, 0]
        self.target_r[env_ids] = init_drum[:, 1]
        self.target_waist[env_ids] = self.pair_waist[env_ids, init_drum[:, 1], init_drum[:, 0]]
        self.waist_s[env_ids] = 0.0
        self.waist_new[env_ids] = True                                              # 리셋 땐 남은 시간을 몰라서 첫 스텝에서 D를 잡음
        self.ref_waist[env_ids] = self.target_waist[env_ids]
        self.ref_from[env_ids] = self.target_waist[env_ids]
        self.ref_vel[env_ids] = 0.0
        self.yaw_s[env_ids] = 0.0
        self.yaw_D[env_ids] = self.horizon_s
        self.yaw_new[env_ids] = True                                                # 첫 스텝에서 D를 잡음
        self.ref_yaw_vel[env_ids] = 0.0
        self.ref_yaw[env_ids] = init_yaw

    def update(
            self,
            joint_pos: torch.Tensor,
            hit_pos: torch.Tensor,
            arm_drum: torch.Tensor,
            arm_t: torch.Tensor,
            arm_valid: torch.Tensor,
            hit_per_arm: torch.Tensor,
            waist_q: torch.Tensor,
    ) -> AlignmentTarget:
        # joint_pos:   (N, 9) 로봇 좌표계 관절각 (ctrl 관절 순서)
        # hit_pos:     (N, 2, M, 3) 손별 타격점 [왼손, 오른손]
        # arm_drum:    (N, 2) 플래너가 배정한 손별 다음 음표 드럼 [왼손, 오른손]
        # arm_t:       (N, 2) 손별 다음 음표까지 남은 시간 (0~1, 없으면 1)
        # arm_valid:   (N, 2) 손별 다음 음표 있음
        # hit_per_arm: (N, 2, M) 이번 스텝 타격 (가상 타격) [왼손, 오른손]
        # waist_q:     (N,) 양자화된 허리 q0 (실기 측정값과 같은 엔코더 칸, 어깨 yaw 끝점 계산)
        ar = self.env_arange

        # 1) 손별 직전 드럼 갱신
        hit_any = hit_per_arm.any(dim=-1)                                           # (N, 2)
        torch.where(hit_any, hit_per_arm.int().argmax(dim=-1), self.prev_drum, out=self.prev_drum)

        # 2) 목표 드럼 = 플래너가 배정한 손별 다음 음표 (배정 없는 손은 직전 드럼에 머묾)
        prev_l, prev_r = self.target_l.clone(), self.target_r.clone()
        torch.where(arm_valid[:, 0], arm_drum[:, 0], self.prev_drum[:, 0], out=self.target_l)
        torch.where(arm_valid[:, 1], arm_drum[:, 1], self.prev_drum[:, 1], out=self.target_r)

        # 3) 목표 허리: 이전 목표 허리가 새 쌍에서도 B 안(방향 가능 ∩ 두 손 다 d ≤ d_th)이면 유지
        #    B 밖이면 쌍 표, 표도 불가(교차 등)면 이전 목표 유지
        pR = hit_pos[ar, 1, self.target_r]                                          # (N, 3)
        pL = hit_pos[ar, 0, self.target_l]
        keep = self._reach_check(pR, pL, self.target_waist[:, None])[3].squeeze(1)  # (N,) 이전 목표 ∈ B
        ok = torch.isfinite(self.pair_cost[ar, self.target_r, self.target_l])
        table = torch.where(ok, self.pair_waist[ar, self.target_r, self.target_l], self.target_waist)
        prev_waist = self.target_waist.clone()                                      # 바뀌기 전 θ0* (기준 궤적 시계용)
        torch.where(keep, self.target_waist, table, out=self.target_waist)
        t = arm_t.masked_fill(~arm_valid, 1.0).amin(dim=-1)                         # 가장 가까운 배정 음표 (없으면 1)
        self.t.copy_(t)

        # 4) 허리 기준 궤적: θ0*가 바뀌면 s=0, D=남은 시간. θ0*가 안 바뀌면 s += step_dt, D 유지
        changed = (self.target_waist != prev_waist) | self.waist_new
        self.waist_new[:] = False
        torch.where(changed, torch.zeros_like(self.waist_s), self.waist_s + self.step_dt, out=self.waist_s)
        moved = torch.stack([self.target_l != prev_l, self.target_r != prev_r], dim=1) & arm_valid   # (N, 2) 목표 드럼이 바뀐 손
        t_move = torch.where(moved.any(dim=-1), arm_t.masked_fill(~moved, 1.0).amin(dim=-1), t)       # 바뀐 손의 다음 음표 (없으면 t)
        torch.where(changed, (t_move * self.horizon_s).clamp(min=self.step_dt), self.waist_D, out=self.waist_D)
        torch.where(changed, self.ref_waist, self.ref_from, out=self.ref_from)
        tau = (self.waist_s / self.waist_D).clamp(0.0, 1.0)                       # τ = clip((t − t_k) / T_k, 0, 1)
        self.ref_waist.copy_(self.ref_from + (self.target_waist - self.ref_from) * tau ** 3 * (10 - 15 * tau + 6 * tau ** 2))  # s(τ)
        self.ref_vel.copy_((self.target_waist - self.ref_from) * 30 * tau ** 2 * (1 - tau) ** 2 / self.waist_D)             # θ̇0_d = ds/dτ / D

        # 5) 어깨 yaw 기준 궤적: 끝점 θk* = 양자화된 실제 허리 q0 기준, 그 손 목표 드럼이 바뀌면 직전 θk_d 에서 다시 시작
        q_yaw = joint_pos[:, self.j_yaw]                                  # (N, 2) [오른, 왼]
        yaw_end = q_yaw + self._yaw_errors(joint_pos, hit_pos, waist_q)             # (N, 2) θk* (관절 각도 근처로 표현)
        prev_ref_yaw = self.ref_yaw.clone()                                         # 직전 스텝 θk_d (속도 차분용)
        moved_yaw = torch.stack([self.target_r != prev_r, self.target_l != prev_l], dim=1) | self.yaw_new[:, None]   # (N, 2) 목표 드럼이 바뀐 손
        self.yaw_new[:] = False
        t_yaw = arm_t.flip(1).masked_fill(~arm_valid.flip(1), 1.0)            # (N, 2) 그 손 다음 음표까지 남은 시간 (없으면 1) [오른, 왼]
        torch.where(moved_yaw, torch.zeros_like(self.yaw_s), self.yaw_s + self.step_dt, out=self.yaw_s)
        torch.where(moved_yaw, (t_yaw * self.horizon_s).clamp(min=self.step_dt), self.yaw_D, out=self.yaw_D)
        torch.where(moved_yaw, self.ref_yaw, self.ref_yaw_from, out=self.ref_yaw_from)
        tau_yaw = (self.yaw_s / self.yaw_D).clamp(0.0, 1.0)
        self.ref_yaw.copy_(self.ref_yaw_from + self._wrap(yaw_end - self.ref_yaw_from) * tau_yaw ** 3 * (10 - 15 * tau_yaw + 6 * tau_yaw ** 2))  # θk_d
        self.ref_yaw_vel.copy_(self._wrap(self.ref_yaw - prev_ref_yaw) / self.step_dt)     # θ̇k_d = θk_d 스텝 차분
        return self.target()

    def _yaw_errors(self, joint_pos: torch.Tensor, hit_pos: torch.Tensor, waist_ref: torch.Tensor) -> torch.Tensor:
        # 허리 각도 waist_ref 기준 목표 어깨 yaw - 현재 어깨 yaw [rad], -π ~ π -> (N, 2) [오른, 왼]
        ar = self.env_arange
        q1 = joint_pos[:, self.j_r]
        q2 = joint_pos[:, self.j_l]
        pR = hit_pos[ar, 1, self.target_r, :2]
        pL = hit_pos[ar, 0, self.target_l, :2]
        ref = waist_ref
        th1 = torch.atan2(pR[:, 1] - self.l * torch.sin(ref), pR[:, 0] - self.l * torch.cos(ref)) - ref
        th2 = torch.atan2(pL[:, 1] + self.l * torch.sin(ref), pL[:, 0] + self.l * torch.cos(ref)) - ref
        return torch.stack([self._wrap(th1 - q1), self._wrap(th2 - q2)], dim=1)

    def _reach_check(self, pR: torch.Tensor, pL: torch.Tensor, th: torch.Tensor):
        # pR, pL: (n, 3) 오른손·왼손 목표 드럼 x, y, z
        # th:     허리 각도, (1, G) = 표 만들 때 후보 전체 / (n, 1) = 매 스텝 직전 목표 허리
        # -> q1, q2 (필요한 어깨 yaw), ok_yaw (방향 가능), ok_all (교집합 B), dR, dL (어깨 -> 드럼 거리)
        q1 = self._wrap_yaw(torch.atan2(pR[:, 1:2] - self.l * torch.sin(th), pR[:, 0:1] - self.l * torch.cos(th)) - th)
        q2 = self._wrap_yaw(torch.atan2(pL[:, 1:2] + self.l * torch.sin(th), pL[:, 0:1] + self.l * torch.cos(th)) - th)
        ok_yaw = (q1 >= self.r_lim[0]) & (q1 <= self.r_lim[1]) & (q2 >= self.l_lim[0]) & (q2 <= self.l_lim[1])

        # 어깨 -> 드럼 거리 (어깨: 허리 축에서 l, 높이 z_s)
        dR = torch.sqrt((pR[:, 0:1] - self.l * torch.cos(th)) ** 2 + (pR[:, 1:2] - self.l * torch.sin(th)) ** 2
                        + (pR[:, 2:3] - self.z_s) ** 2)
        dL = torch.sqrt((pL[:, 0:1] + self.l * torch.cos(th)) ** 2 + (pL[:, 1:2] + self.l * torch.sin(th)) ** 2
                        + (pL[:, 2:3] - self.z_s) ** 2)
        ok_all = ok_yaw & (dR <= self.d_th) & (dL <= self.d_th)
        return q1, q2, ok_yaw, ok_all, dR, dL

    def _solve_waist(self, pR: torch.Tensor, pL: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # pR, pL: (n, 3) 오른손·왼손 목표 드럼 x, y, z -> (θ0*, 점수), 방향부터 가능한 허리가 없으면 점수 = inf
        # 목표 허리 = 방향 가능 ∩ 두 손 다 거리 ≤ d_th (교집합 B) 중 L 최소. B가 없으면 방향 가능한 허리 중 넘은 거리² 합 최소
        th = self.waist_grid[None, :]                                               # (1, G)
        q1, q2, ok_yaw, ok_all, dR, dL = self._reach_check(pR, pL, th)              # (n, G) 방향 가능, 교집합 B, 거리
        has_all = ok_all.any(dim=1, keepdim=True)
        ok = torch.where(has_all, ok_all, ok_yaw)                                   # B가 없으면 방향 가능 범위

        # 허리 범위 = 가능한 첫 허리 ~ 마지막 허리 (실제 로봇 서버와 같은 방식)
        G = th.shape[1]
        idx = torch.arange(G, device=th.device).expand_as(ok)
        lo = torch.where(ok, idx, torch.full_like(idx, G)).min(dim=1).values
        hi = torch.where(ok, idx, torch.full_like(idx, -1)).max(dim=1).values
        valid = hi >= 0
        q0_min = self.waist_grid[lo.clamp(max=G - 1)][:, None]
        span = (self.waist_grid[hi.clamp(min=0)][:, None] - q0_min).clamp(min=1e-6)

        L = self.cfg.w1 * torch.cos(q1 + q2) + self.cfg.w2 * torch.cos(2 * math.pi * (th - q0_min) / span)
        over2 = (dR - self.d_th).clamp(min=0.0) ** 2 + (dL - self.d_th).clamp(min=0.0) ** 2   # 넘은 거리² 합
        score = torch.where(has_all, L, over2)                                      # B가 있으면 L, 없으면 덜 넘는 곳
        score = torch.where(ok, score, torch.full_like(score, float("inf")))
        k = score.argmin(dim=1)
        s_min = score.gather(1, k[:, None]).squeeze(1)
        return self.waist_grid[k], torch.where(valid, s_min, torch.full_like(s_min, float("inf")))

    @staticmethod
    def _wrap(a: torch.Tensor) -> torch.Tensor:
        # 각도 차이를 -π ~ π 로
        return torch.remainder(a + math.pi, 2 * math.pi) - math.pi

    @staticmethod
    def _wrap_yaw(a: torch.Tensor) -> torch.Tensor:
        # 어깨 yaw를 -π/2 ~ 3π/2 로 (관절 제한 0~180°가 경계에 걸리지 않게)
        return torch.remainder(a + math.pi / 2, 2 * math.pi) - math.pi / 2


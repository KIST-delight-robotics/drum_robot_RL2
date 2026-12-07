"""
악보 채점 (게임 규칙): 스틱 타격 (StickHits) 을 악보 음표와 맞춤 -> 맞힘 / 시간 오차 / 잘못 침 / 놓침
음표별 담당 손은 NoteAssigner 가 set_target_arm 으로 씀 (notes_at, is_matched 로 읽어 감)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch    # pyright: ignore[reportMissingImports]

from .stick_hit_detector import StickHits


@dataclass
class ScoreResult:
    matched: torch.Tensor            # (N, M) bool   음표를 새로 맞힘 (매칭 범위 안, 담당 손, 정상 타격)
    time_error: torch.Tensor         # (N, M) float  친 시각 - 음표 시각 [s] (+면 늦음, matched 일 때만 유효)
    wrong_hit: torch.Tensor          # (N, M) bool   잘못 침: 매칭 범위 밖 / 이미 맞힌 음표를 또 침 / 담당이 아닌 손
    wrong_arm: torch.Tensor          # (N, M) bool   잘못 침 중 담당이 아닌 손으로 친 것 (기록용: tests/play_drumsolo_hits)
    missed: torch.Tensor             # (N, M) bool   뒤쪽 매칭 범위가 끝날 때까지 못 맞힌 음표
    matched_speed: torch.Tensor      # (N, M) float  맞힌 손의 내려치는 속도 [m/s] (matched 일 때만 유효)
    matched_wrist_vel: torch.Tensor  # (N, M) float  맞힌 손의 접촉 직전 손목 각속도 [rad/s] (matched 일 때만 유효)
    matched_wrist_drop: torch.Tensor # (N, M) float  맞힌 손의 내려친 폭 [rad] = 손목 각도(접촉 T_down 전) - 손목 각도(접촉 직전)
    matched_T: torch.Tensor          # (N, M) float  맞힌 음표의 같은 손 음표 간격 T [s] (wrist_T_min_s ~ wrist_T_max_s)


@dataclass
class ScoreMatcherCfg:
    max_match_window_s: float = 0.15    # 음표 매칭 범위 최댓값 [s] (앞뒤 각각, 이웃 음표와의 간격 / 2 로 줄어듦)

    # 손목 내려친 폭 (보상용): 같은 손 음표 간격 T -> 실기 내려치는 시간 T_down = min(0.5T, wrist_down_max_s) (실기 state_motion_generator.cpp HIT_TO_HIT)
    wrist_T_min_s: float = 0.1          # T 하한 [s] (옛 보상 f03b27b 과 같음)
    wrist_T_max_s: float = 1.0          # T 상한 [s] (그 손이 직전에 맞힌 음표가 없으면 이 값)
    wrist_down_max_s: float = 0.25      # 내려치는 시간 상한 [s] (T >= 0.5 s 이면 이 값). StickHitDetector 손목 기록 길이도 이 값


class ScoreMatcher:
    def __init__(self, cfg: ScoreMatcherCfg, num_envs: int, num_drums: int, episode_length_step: int,
                 hit_window_step: int, step_dt: float, num_substeps: int, device):
        N, T, M = num_envs, episode_length_step, num_drums
        self.cfg = cfg
        self.device = device
        self.T = T
        self.max_window = hit_window_step                                                 # 매칭 범위 최댓값 [스텝]
        self.step_dt = step_dt
        self.dt_phys = step_dt / num_substeps                                             # 물리 스텝 [s] (내려친 폭의 기록 칸 환산)

        self.target = torch.zeros((N, T, M), device=device, dtype=torch.bool)             # 음표 (악보)
        self.matched_target = torch.zeros((N, T, M), device=device, dtype=torch.bool)     # 이미 맞힌 음표
        self.win_early = torch.zeros((N, T, M), device=device, dtype=torch.float32)       # 음표별 앞쪽(일찍) 매칭 범위 [스텝]
        self.win_late = torch.zeros((N, T, M), device=device, dtype=torch.float32)        # 음표별 뒤쪽(늦게) 매칭 범위 [스텝]
        self.target_arm = torch.full((N, T + 1, M), -1, device=device, dtype=torch.int8)  # 음표별 담당 손 (0 왼손, 1 오른손, -1 미배정), 마지막 열은 버리는 칸
        self.arm_idx = torch.tensor([0, 1], device=device).view(1, 2, 1)                 # 손 번호 [왼손, 오른손]
        self.env_arange = torch.arange(N, device=device)
        self.last_note_step = torch.full((N, 2), -10 ** 6, device=device, dtype=torch.long)   # 손별 직전에 맞힌 음표의 악보 스텝 (없으면 아주 과거 -> T 상한)

    def reset(self, env_ids: torch.Tensor, rds: torch.Tensor):
        # rds: (N, T, M) 전체 악보. env_ids 행만 사용 (rds.reset 이후에 호출)
        target = rds[env_ids] > 0
        early, late = self._compute_match_window(target)
        self.target[env_ids] = target
        self.win_early[env_ids] = early
        self.win_late[env_ids] = late
        self.matched_target[env_ids] = False
        self.target_arm[env_ids] = -1
        self.last_note_step[env_ids] = -10 ** 6

    def set_target_arm(self, steps: torch.Tensor, ev_arm: torch.Tensor, ev_off: torch.Tensor):
        # 플래너 배정 -> 음표별 담당 손. 확정 전 배정은 매 스텝 덮어쓰고, 확정 뒤엔 같은 값이 다시 써짐
        # steps:  (N,) 현재 스텝
        # ev_arm: (N, K, M) 0 왼손 / 1 오른손 / -1 없음
        # ev_off: (N, K) 이벤트까지 남은 스텝
        N, K, M = ev_arm.shape
        T = self.target_arm.shape[1] - 1
        abs_step = steps.long()[:, None] + ev_off                                        # (N, K) 이벤트의 절대 스텝
        has = (ev_arm >= 0).any(dim=-1) & (abs_step < T)                                 # (N, K) 실제 이벤트
        slot = torch.where(has, abs_step, torch.full_like(abs_step, T))                  # 없는 이벤트는 버리는 칸
        n = self.env_arange.view(N, 1, 1).expand(N, K, M)
        s = slot.unsqueeze(-1).expand(N, K, M)
        m = torch.arange(M, device=self.device).view(1, 1, M).expand(N, K, M)
        cur = self.target_arm[n, s, m]
        self.target_arm[n, s, m] = torch.where(ev_arm >= 0, ev_arm, cur)                # 배정된 드럼만 갱신

    def notes_at(self, steps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 스텝 steps (N,) 의 악보 음표 (N, M) bool, 담당 손 (N, M) long (0 왼손, 1 오른손, -1 미배정). 에피소드 끝을 넘으면 마지막 스텝
        s = steps.clamp(max=self.target.shape[1] - 1)
        return self.target[self.env_arange, s], self.target_arm[self.env_arange, s].long()

    def is_matched(self, note_step: torch.Tensor, drum: torch.Tensor) -> torch.Tensor:
        # 음표 (스텝 note_step, 드럼 drum) 를 이미 맞혔는지. note_step, drum: (N, A) -> (N, A) bool
        return self.matched_target[self.env_arange[:, None], note_step, drum]

    def step(self, hits: StickHits, steps: torch.Tensor) -> ScoreResult:
        # hits: 이번 정책 스텝의 스틱 타격, steps: (N,) 현재 스텝. 이번 정책 스텝 구간 = (steps - 1, steps]
        # 음표 후보 시점 k = steps + d (d = -W-1 ~ W, D 개) 를 한꺼번에 계산. 축 순서 (N, D, 손 2, M)
        N, _, M = hits.hit_per_arm.shape
        T, W, dt = self.T, self.max_window, self.step_dt
        D = 2 * W + 2
        t_arm = hits.hit_time[:, None]                                                  # (N, 1, 2, M) 손별 타격 시각 [스텝]
        hist_arm, idx_c = hits.wrist_hist, hits.onset_idx
        theta_c = hist_arm.gather(2, idx_c)                                             # (N, 2, M) 접촉 직전 손목 각도

        d_ar = torch.arange(D, device=self.device)
        k = steps[:, None] + (d_ar - W - 1)                                             # (N, D) 음표 후보 시점
        valid = (k >= 0) & (k < T)
        kc = k.clamp(0, T - 1)
        kf = kc.float()
        ar = self.env_arange[:, None]                                                   # (N, 1)
        target = self.target[ar, kc]                                                    # (N, D, M)
        early, late = self.win_early[ar, kc], self.win_late[ar, kc]
        owner = self.target_arm[ar, kc][:, :, None].long()                             # (N, D, 1, M) 담당 손
        done = self.matched_target[ar, kc]                                              # (N, D, M) 이번 스텝 전에 맞힌 음표

        # ---- 매칭: 같은 드럼 음표 k 의 범위 [k - 앞쪽, k + 뒤쪽] 안 타격 중 담당 손으로 친 것만 맞힘 ----
        # 범위끼리 맞닿기만 하고 겹치지 않음. 맞닿은 경계의 타격은 앞 시점 범위가 가져감 (d 축 누적합)
        # 범위 안이지만 담당이 아닌 손으로 친 타격 -> 잘못 침 (음표는 남아서 담당 손이 아직 칠 수 있음)
        in_window = (t_arm >= (kf[..., None] - early)[:, :, None]) & (t_arm <= (kf[..., None] + late)[:, :, None])
        m_all = hits.hit_per_arm[:, None] & (valid[..., None] & target)[:, :, None] & in_window   # (N, D, 2, M)
        mi = m_all.to(torch.int32)
        m = m_all & (mi.cumsum(dim=1) - mi == 0)                                        # 앞 시점 범위에 안 든 타격만
        arm_ok = (owner < 0) | (owner == self.arm_idx[:, None])                         # 미배정이면 아무 손
        mo = m & arm_ok                                                                 # 담당 손으로 친 범위 안 타격
        ok_hit = mo.any(dim=2)                                                          # (N, D, M)
        new = ok_hit & ~done                                                            # 새로 맞힘
        duplicate = (ok_hit & done).any(dim=1)                                          # 이미 맞힌 음표를 또 침 -> 잘못 침
        wrong_arm = (m & ~arm_ok).any(dim=2).any(dim=1)                                 # 담당이 아닌 손으로 침 -> 잘못 침
        matched = new.any(dim=1)
        wrong_hit = (hits.hit_per_arm & ~m.any(dim=1)).any(dim=1) | duplicate | wrong_arm   # 어떤 범위에도 안 든 타격 + 중복 + 다른 손

        # 손별 직전 음표: 앞 시점 d' < d 에서 그 손이 새로 맞힌 음표 (kc 는 d 를 따라 커짐 -> 누적 최댓값), 없으면 이번 스텝 전 값
        new_arm = (mo & new[:, :, None]).any(dim=-1)                                    # (N, D, 2) 이번에 음표를 새로 맞힌 손
        NONE = -10 ** 9
        upto = torch.cummax(torch.where(new_arm, kc[..., None], torch.full_like(new_arm, NONE, dtype=torch.long)), dim=1).values
        before = torch.cat([torch.full_like(upto[:, :1], NONE), upto[:, :-1]], dim=1)  # (N, D, 2) d 직전까지
        last = torch.where(before > NONE, before, self.last_note_step[:, None])
        torch.where(upto[:, -1] > NONE, upto[:, -1], self.last_note_step, out=self.last_note_step)

        # 내려친 폭: 같은 손 음표 간격 T (이번 음표 - 그 손이 직전에 맞힌 음표, 악보 시각) -> T_down 전 각도 - 접촉 직전 각도
        T_arm = ((kc[..., None] - last).float() * dt).clamp(self.cfg.wrist_T_min_s, self.cfg.wrist_T_max_s)   # (N, D, 2) [s]
        T_down = torch.clamp(0.5 * T_arm, max=self.cfg.wrist_down_max_s)                                     # 실기 내려치는 시간 [s]
        lag = torch.round(T_down / self.dt_phys).long()                                                      # [물리 스텝]
        idx = (idx_c[:, None] - lag[..., None]).clamp(min=0)                                                 # (N, D, 2, M)
        drop = hist_arm[:, None].expand(-1, D, -1, -1).gather(3, idx) - theta_c[:, None]                     # (N, D, 2, M) 내려친 폭 [rad]
        inf = float("inf")
        dsel = torch.where(mo, drop, -inf)
        a_best = dsel.argmax(dim=2, keepdim=True)                                                            # (N, D, 1, M) 담당 손 (둘 다면 폭 큰 손)

        # 결과 값: 새로 맞힌 마지막 시점 d 의 값 (같은 드럼 음표 둘을 한 스텝에 맞히면 늦은 음표)
        hit_t = torch.where(mo, t_arm, inf).amin(dim=2)                                                      # (N, D, M) 담당 손 타격 시각
        spd = torch.where(mo, hits.impact_speed[:, None], -inf).amax(dim=2)                                  # 담당 손 내려치는 속도
        wsp = torch.where(mo, hits.wrist_vel[:, None], -inf).amax(dim=2)                                     # 담당 손 손목 각속도
        d_last = torch.where(new, d_ar[None, :, None], -1).amax(dim=1, keepdim=True)                         # (N, 1, M)
        di = d_last.clamp(min=0)
        has = d_last[:, 0] >= 0

        def pick(v):                                                                     # (N, D, M) -> (N, M), 맞힌 게 없으면 0
            return torch.where(has, v.gather(1, di)[:, 0], 0.0)
        time_error = pick((hit_t - kf[..., None]) * dt)                                 # +면 늦음 [s]
        matched_speed = pick(spd)
        matched_wrist_vel = pick(wsp)
        matched_wrist_drop = pick(dsel.gather(2, a_best)[:, :, 0])
        matched_T = pick(T_arm[..., None].expand_as(drop).gather(2, a_best)[:, :, 0])

        # 맞힌 음표 표시 (유효한 시점끼리는 k 가 겹치지 않음. 무효 시점은 new = False 라 아무것도 안 바꿈)
        flat = self.matched_target.view(torch.uint8).view(-1)
        pos = ((self.env_arange[:, None] * T + kc) * M)[..., None] + torch.arange(M, device=self.device)    # (N, D, M)
        flat.scatter_reduce_(0, pos.view(-1), new.view(-1).to(torch.uint8), reduce="amax")

        # ---- 놓침: 뒤쪽 범위 끝(k + 뒤쪽)이 이번 정책 스텝 구간 안에 들어온 못 맞힌 음표 (시점 d <= 0) ----
        E = W + 2
        kc_m, km = kc[:, :E], k[:, :E]
        end = kf[:, :E, None] + late[:, :E]
        s_lo = (steps - 1).float()[:, None, None]
        s_hi = steps.float()[:, None, None]
        missed = ((km >= 0)[..., None] & target[:, :E] & ~self.matched_target[ar, kc_m] & (end > s_lo) & (end <= s_hi)).any(dim=1)

        return ScoreResult(
            matched=matched,
            time_error=time_error,
            wrong_hit=wrong_hit,
            wrong_arm=wrong_arm,
            missed=missed,
            matched_speed=matched_speed,
            matched_wrist_vel=matched_wrist_vel,
            matched_wrist_drop=matched_wrist_drop,
            matched_T=matched_T,
        )

    def _compute_match_window(self, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # target: (n, T, M) bool -> 음표별 (앞쪽, 뒤쪽) 매칭 범위 [스텝]
        # 앞쪽 = min(최대 범위, 이전 음표까지 간격 / 2), 뒤쪽 = min(최대 범위, 다음 음표까지 간격 / 2)
        n, T, M = target.shape
        W = float(self.max_window)
        BIG = 10 ** 6
        idx = torch.arange(T, device=target.device).view(1, T, 1).expand(n, T, M)

        # 같은 드럼 이전 음표 시점 (자기 제외)
        last = torch.cummax(torch.where(target, idx, torch.full_like(idx, -BIG)), dim=1).values
        prev_t = torch.full_like(last, -BIG)
        prev_t[:, 1:] = last[:, :-1]

        # 같은 드럼 다음 음표 시점 (자기 제외)
        first = torch.where(target, idx, torch.full_like(idx, BIG))
        first = torch.flip(torch.cummin(torch.flip(first, dims=[1]), dim=1).values, dims=[1])
        next_t = torch.full_like(first, BIG)
        next_t[:, :-1] = first[:, 1:]

        early = torch.clamp((idx - prev_t).float() / 2, max=W)
        late = torch.clamp((next_t - idx).float() / 2, max=W)
        zero = torch.zeros_like(early)
        return torch.where(target, early, zero), torch.where(target, late, zero)

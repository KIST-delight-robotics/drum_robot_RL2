"""
보상 계산 (허리·어깨 정렬, 타격 없이 학습하는 실험)

정렬    w_align × (허리·어깨 yaw 정렬)
        손별 목표 드럼 = 스티킹 플래너가 배정한 그 손의 다음 음표 (배정 없으면 그 손이 직전에 친 드럼)
        직전 드럼은 가상 타격(음표 시각에 담당 손이 쳤다고 간주)으로 갱신 (drumrobot_env._virtual_hits)
        목표 허리 = (두 팔이 드럼을 향할 수 있음 ∩ 두 손 다 d ≤ d_th) 인 허리 중 식 (6) L 최소
                    단, 이전 목표 허리가 새 쌍에서도 교집합 안이면 바꾸지 않고 유지
행동 변화 (모든 관절)
        -w_act_rate × Σ_j (a_j,t - a_j,t-1)²   (행동 = 목표 속도라서 변화량 = 가속, 고정 관절은 행동이 0이라 0)
허리 속도 (기준 궤적 속도 추종, 매 스텝)
        -w_vel × |q̇0 - θ̇0_d|
        (θ0_d = θ0*가 바뀌면 직전 θ0_d 에서 θ0* 로 가는 최소 저크 궤적, 이동 시간 D = 바뀐 순간 다음 음표까지 남은 시간. 도착 뒤엔 θ̇0_d = 0 = 가만히 있어야 함)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
                # 실제 패키지 누락이 아니라 Isaac Sim이 런타임에서 import path를 추가하는 구조 때문
import torch    # pyright: ignore[reportMissingImports]

from .specs import EnvRuntimeSpec, Instruments, RobotSpec
from .hit_detector import HitResult


# ============================================================
# 정렬 보상 (허리·어깨 yaw): 다음 타격 드럼 쪽으로 허리와 어깨 yaw를 정렬
#   손별 목표 드럼 = 스티킹 플래너가 배정한 그 손의 다음 음표 (배정 없으면 그 손이 직전에 친 드럼)
#   목표 허리 θ0* = (오른손 드럼, 왼손 드럼) 쌍에서 식 (6) L = w1·cos(q1 + q2) + w2·cos(2π(q0 - q0,min) / (q0,max - q0,min)) 최소
#       후보 허리 = 방향 가능 (q1, q2 관절 범위 안) ∩ 두 손 다 어깨 -> 드럼 거리 ≤ d_th, q0,min ~ q0,max = 그 범위의 양 끝
#       이전 목표 허리가 새 쌍의 후보 허리 안이면 θ0* 유지 (도달 가능하면 허리를 움직이지 않음)
#       θ1* = atan2(y1 - l·sin q0, x1 - l·cos q0) - q0      오른손 목표 드럼 (x1, y1)
#       θ2* = atan2(y2 + l·sin q0, x2 + l·cos q0) - q0      왼손 목표 드럼 (x2, y2)
#   보상 -exp(-k_time·t) × [w_waist·|q0 - θ0*| + w_yaw·(|q1 - θ1*| + |q2 - θ2*|)]
# ============================================================

@dataclass
class AlignmentRewardCfg:
    w_waist: float = 1.0            # 허리 항 가중치
    w_yaw: float = 0.5              # 어깨 yaw 항 가중치 (허리만 학습: 어깨 고정이라 0, 원래 3.0)
    w1: float = 2.0                 # 식 (6) 첫째 항: 양 어깨 yaw 합이 180°에 가깝게
    w2: float = 1.0                 # 식 (6) 둘째 항: 허리가 범위 가운데에 가깝게
    k_time: float = 0.0             # 시간 가중 exp(-k_time × t)
    waist_step_deg: float = 0.5     # 허리 샘플링 간격 [deg]
    reach_ratio: float = 0.85      # 거리 문턱 d_th = reach_ratio × 팔 최대 길이 (상완 + 하완 + 스틱)
    # arrive_ratio: float = 0.9       # 기준 궤적 (허리 θ0_d, 어깨 yaw θk_d) 이동 시간 D = arrive_ratio × 다음 음표까지 남은 시간 (1.0 = 치는 순간 도착, 작을수록 일찍 도착)

class AlignmentReward:
    def __init__(
            self,
            device: torch.device | str,
            cfg: AlignmentRewardCfg,
            env: EnvRuntimeSpec,
            joint_names: list,
            shoulder_z: float,
    ):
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

        N, M = env.num_envs, len(Instruments().all)
        self.M = M
        self.pair_waist = torch.zeros((N, M, M), device=device)                     # [env, 오른손 드럼 i, 왼손 드럼 j] -> θ0*
        self.pair_cost = torch.full((N, M, M), float("inf"), device=device)         # -> 고른 허리의 점수 (방향부터 불가면 inf)
        self.prev_drum = torch.zeros((N, 2), device=device, dtype=torch.long)       # 손별 직전 드럼 [왼손, 오른손] -> 드럼이 배정이 되지 않으면 직전 드럼으로 목표 유지
        self.target_r = torch.zeros(N, device=device, dtype=torch.long)             # 현재 목표 드럼 (오른손)
        self.target_l = torch.zeros(N, device=device, dtype=torch.long)             # 현재 목표 드럼 (왼손)
        self.target_waist = torch.zeros(N, device=device)                           # 현재 목표 허리 θ0*
        self.env_arange = torch.arange(N, device=device)

        # 허리 기준 궤적: θ0*가 바뀌면 직전 θ0_d 에서 θ0* 로 최소 저크 (이동 시간 D), 정렬 오차·속도 벌·관측에 씀
        self.step_dt = env.step_dt                                                  # 정책 스텝 [s] (15 ms)
        self.horizon_s = (env.max_lookahead_step - 1) * env.step_dt                 # 남은 시간 1.0의 길이 [s] (65칸 × 15 ms = 0.975 s)
        self.waist_s = torch.zeros(N, device=device)                                # s: θ0*가 바뀐 뒤 지난 시간 [s]
        self.waist_D = torch.full((N,), self.horizon_s, device=device)              # D: θ0*가 바뀐 순간 다음 음표까지 남은 시간 [s]
        self.waist_new = torch.ones(N, device=device, dtype=torch.bool)             # 리셋 직후 첫 스텝을 θ0* 바뀜으로 셈
        self.ref_waist = torch.zeros(N, device=device)                              # θ0_d
        self.ref_from = torch.zeros(N, device=device)                               # θ_from: θ0*가 바뀐 순간의 θ0_d
        self.ref_vel = torch.zeros(N, device=device)                                # θ̇0_d [rad/s]

        # 어깨 yaw 기준 궤적 (손별 [오른, 왼]): 그 손 목표 드럼이 바뀌면 직전 θk_d 에서 θk*(실제 q0) 로 최소 저크, 속도는 θk_d 스텝 차분
        self.yaw_s = torch.zeros((N, 2), device=device)                             # 그 손 목표 드럼이 바뀐 뒤 지난 시간 [s]
        self.yaw_D = torch.full((N, 2), self.horizon_s, device=device)              # 바뀐 순간 그 손 다음 음표까지 남은 시간 [s]
        self.yaw_new = torch.ones(N, device=device, dtype=torch.bool)               # 리셋 직후 첫 스텝을 목표 드럼 바뀜으로 셈
        self.ref_yaw = torch.zeros((N, 2), device=device)                           # θk_d (리셋 때 env 가 시작 어깨 yaw 로 채움)
        self.ref_yaw_from = torch.zeros((N, 2), device=device)                      # 그 손 목표 드럼이 바뀐 순간의 θk_d
        self.ref_yaw_vel = torch.zeros((N, 2), device=device)                       # θ̇k_d [rad/s] = (이번 θk_d − 직전 θk_d) / step_dt

    def reset(self, env_ids: torch.Tensor, drum_pos: torch.Tensor, init_drum: torch.Tensor):
        # drum_pos:  (N, M, 3) 환경 좌표 (x, y는 IK 좌표와 같음)
        # init_drum: (n, 2) 시작 자세 드럼 [왼손, 오른손]
        p = drum_pos[env_ids]                # (n, M, 3) 높이차까지 쓰므로 x, y, z
        for i in range(self.M):             # 오른손 드럼
            for j in range(self.M):         # 왼손 드럼
                waist, cost = self._solve_waist(p[:, i], p[:, j])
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
        self.yaw_new[env_ids] = True                                                # 첫 스텝에서 D를 잡음 (ref_yaw 는 env 가 시작 자세로 채움)
        self.ref_yaw_vel[env_ids] = 0.0

    def compute(
            self,
            joint_pos: torch.Tensor,
            drum_pos: torch.Tensor,
            arm_drum: torch.Tensor,
            arm_t: torch.Tensor,
            arm_valid: torch.Tensor,
            hit_per_arm: torch.Tensor,
            waist_q: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        # joint_pos:   (N, 9) 로봇 좌표계 관절각 (ctrl 관절 순서)
        # drum_pos:    (N, M, 3)
        # arm_drum:    (N, 2) 플래너가 배정한 손별 다음 음표 드럼 [왼손, 오른손]
        # arm_t:       (N, 2) 손별 다음 음표까지 남은 시간 (0~1, 없으면 1)
        # arm_valid:   (N, 2) 손별 다음 음표 있음
        # hit_per_arm: (N, 2, M) 이번 스텝 타격 [왼손, 오른손]
        ar = self.env_arange

        # 1) 손별 직전 드럼 갱신 (실제로 마지막에 친 드럼, 잘못 친 타격 포함)
        hit_any = hit_per_arm.any(dim=-1)                                           # (N, 2)
        self.prev_drum = torch.where(hit_any, hit_per_arm.int().argmax(dim=-1), self.prev_drum)

        # 2) 목표 드럼 = 플래너가 배정한 손별 다음 음표 (배정 없는 손은 직전 드럼에 머묾)
        prev_l, prev_r = self.target_l.clone(), self.target_r.clone()
        self.target_l = torch.where(arm_valid[:, 0], arm_drum[:, 0], self.prev_drum[:, 0])
        self.target_r = torch.where(arm_valid[:, 1], arm_drum[:, 1], self.prev_drum[:, 1])

        # 3) 목표 허리: 이전 목표 허리가 새 쌍에서도 B 안(방향 가능 ∩ 두 손 다 d ≤ d_th)이면 유지
        #    B 밖이면 쌍 표, 표도 불가(교차 등)면 이전 목표 유지
        pR = drum_pos[ar, self.target_r]                                            # (N, 3)
        pL = drum_pos[ar, self.target_l]
        keep = self._reach_check(pR, pL, self.target_waist[:, None])[3].squeeze(1)  # (N,) 이전 목표 ∈ B
        ok = torch.isfinite(self.pair_cost[ar, self.target_r, self.target_l])
        table = torch.where(ok, self.pair_waist[ar, self.target_r, self.target_l], self.target_waist)
        prev_waist = self.target_waist.clone()                                      # 바뀌기 전 θ0* (기준 궤적 시계용)
        self.target_waist = torch.where(keep, self.target_waist, table)
        t = arm_t.masked_fill(~arm_valid, 1.0).amin(dim=-1)                         # 시간 가중: 가장 가까운 배정 음표 (없으면 1)

        # 기준 궤적 시계 갱신: θ0*가 바뀌면 s=0, D=남은 시간. θ0*가 안 바뀌면 s += step_dt, D 유지
        changed = (self.target_waist != prev_waist) | self.waist_new
        self.waist_new[:] = False
        self.waist_s = torch.where(changed, torch.zeros_like(self.waist_s), self.waist_s + self.step_dt)
        moved = torch.stack([self.target_l != prev_l, self.target_r != prev_r], dim=1) & arm_valid   # (N, 2) 목표 드럼이 바뀐 손
        t_move = torch.where(moved.any(dim=-1), arm_t.masked_fill(~moved, 1.0).amin(dim=-1), t)       # 바뀐 손의 다음 음표 (없으면 t)
        # self.waist_D = torch.where(changed, (t * self.horizon_s).clamp(min=self.step_dt), self.waist_D)
        self.waist_D = torch.where(changed, (t_move * self.horizon_s).clamp(min=self.step_dt), self.waist_D)
        # self.waist_D = torch.where(changed, (self.cfg.arrive_ratio * t_move * self.horizon_s).clamp(min=self.step_dt), self.waist_D)   # 남은 시간의 arrive_ratio 지점에 도착
        self.ref_from = torch.where(changed, self.ref_waist, self.ref_from)
        tau = (self.waist_s / self.waist_D).clamp(0.0, 1.0)                       # τ = clip((t − t_k) / T_k, 0, 1)
        self.ref_waist = self.ref_from + (self.target_waist - self.ref_from) * tau ** 3 * (10 - 15 * tau + 6 * tau ** 2)   # s(τ)
        self.ref_vel = (self.target_waist - self.ref_from) * 30 * tau ** 2 * (1 - tau) ** 2 / self.waist_D               # θ̇0_d = ds/dτ / D

        # 4) 오차: 어깨 yaw 목표는 목표 허리 θ0* 기준 (허리를 돌려도 어깨 오차가 안 바뀜 -> 허리로 어깨를 돕지 않음)
        #    관측은 실제 허리 기준 그대로 (drumrobot_env 가 waist_ref 없이 부름, 실기 서버와 같음)
        # err = self.signed_errors(joint_pos, drum_pos, waist_ref=self.target_waist) # (N, 3) 목표 - 현재
        err = self.signed_errors(joint_pos, drum_pos)                               # (N, 3) 목표 - 현재
        self.err_waist = err[:, 0]                                                  # 부호 있는 허리 오차 θ0* - q0 (속도 항에 씀)

        # 어깨 yaw 기준 궤적: 끝점 θk* = 실제 허리 q0 기준 (err 와 같은 목표), 그 손 목표 드럼이 바뀌면 직전 θk_d 에서 다시 시작
        q_yaw = joint_pos[:, [self.j_r, self.j_l]]                                  # (N, 2) [오른, 왼]
        # yaw_end = q_yaw + err[:, 1:]                                                # (N, 2) θk* (관절 각도 근처로 표현)
        yaw_end = q_yaw + self.signed_errors(joint_pos, drum_pos, waist_ref=waist_q)[:, 1:]   # (N, 2) θk* (양자화된 허리 q0 기준, 관절 각도 근처로 표현)
        prev_ref_yaw = self.ref_yaw.clone()                                         # 직전 스텝 θk_d (속도 차분용)
        moved_yaw = torch.stack([self.target_r != prev_r, self.target_l != prev_l], dim=1) | self.yaw_new[:, None]   # (N, 2) 목표 드럼이 바뀐 손
        self.yaw_new[:] = False
        t_yaw = arm_t[:, [1, 0]].masked_fill(~arm_valid[:, [1, 0]], 1.0)            # (N, 2) 그 손 다음 음표까지 남은 시간 (없으면 1) [오른, 왼]
        self.yaw_s = torch.where(moved_yaw, torch.zeros_like(self.yaw_s), self.yaw_s + self.step_dt)
        self.yaw_D = torch.where(moved_yaw, (t_yaw * self.horizon_s).clamp(min=self.step_dt), self.yaw_D)
        # self.yaw_D = torch.where(moved_yaw, (self.cfg.arrive_ratio * t_yaw * self.horizon_s).clamp(min=self.step_dt), self.yaw_D)   # 남은 시간의 arrive_ratio 지점에 도착
        self.ref_yaw_from = torch.where(moved_yaw, self.ref_yaw, self.ref_yaw_from)
        tau_yaw = (self.yaw_s / self.yaw_D).clamp(0.0, 1.0)
        self.ref_yaw = self.ref_yaw_from + self._wrap(yaw_end - self.ref_yaw_from) * tau_yaw ** 3 * (10 - 15 * tau_yaw + 6 * tau_yaw ** 2)   # θk_d
        self.ref_yaw_vel = self._wrap(self.ref_yaw - prev_ref_yaw) / self.step_dt  # θ̇k_d = θk_d 스텝 차분

        # e_waist = err[:, 0].abs()
        e_waist = self._wrap(self.ref_waist - joint_pos[:, self.j_waist]).abs()    # |θ0_d − q0|
        # e_yaw = err[:, 1].abs() + err[:, 2].abs()
        e_yaw = self._wrap(self.ref_yaw - q_yaw).abs().sum(dim=1)                  # |θ1_d − q1| + |θ2_d − q2|

        reward = -torch.exp(-self.cfg.k_time * t) * (self.cfg.w_waist * e_waist + self.cfg.w_yaw * e_yaw)

        log_terms = {
            "align_waist_err_deg": torch.rad2deg(e_waist),
            "align_yaw_err_deg": torch.rad2deg(e_yaw / 2),     # 양 어깨 평균
        }
        return reward, log_terms

    def signed_errors(self, joint_pos: torch.Tensor, drum_pos: torch.Tensor, waist_ref: torch.Tensor | None = None) -> torch.Tensor:
        # 지금 목표(target_waist, target_r, target_l) 기준 정렬 오차 (목표 - 현재) [rad], -π ~ π
        # waist_ref: 어깨 yaw 목표를 계산할 허리 각도 (None = 실제 허리 q0, 관측용 / 보상은 θ0*)
        # -> (N, 3) [허리, 오른 yaw, 왼 yaw]
        ar = self.env_arange
        q0 = joint_pos[:, self.j_waist]
        q1 = joint_pos[:, self.j_r]
        q2 = joint_pos[:, self.j_l]
        pR = drum_pos[ar, self.target_r, :2]
        pL = drum_pos[ar, self.target_l, :2]
        ref = q0 if waist_ref is None else waist_ref
        th1 = torch.atan2(pR[:, 1] - self.l * torch.sin(ref), pR[:, 0] - self.l * torch.cos(ref)) - ref
        th2 = torch.atan2(pL[:, 1] + self.l * torch.sin(ref), pL[:, 0] + self.l * torch.cos(ref)) - ref
        return torch.stack([self._wrap(self.target_waist - q0),
                            self._wrap(th1 - q1),
                            self._wrap(th2 - q2)], dim=1)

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


def _segment_distance(p1: torch.Tensor, q1: torch.Tensor, p2: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    # 두 선분 p1 -> q1, p2 -> q2 사이 최소 거리 (N,) [m] (옛 보상 f03b27b _self_collision_penalty 와 같은 계산, 거리만)
    d1 = q1 - p1  # (N, 3)
    d2 = q2 - p2  # (N, 3)
    r = p1 - p2   # (N, 3)
    a = (d1 * d1).sum(-1)
    e = (d2 * d2).sum(-1)
    b = (d1 * d2).sum(-1)
    c = (d1 * r).sum(-1)
    f = (d2 * r).sum(-1)
    eps = 1e-8
    s0 = torch.clamp((b * f - c * e) / (a * e - b * b + eps), 0.0, 1.0)
    t0 = (b * s0 + f) / (e + eps)
    # t0 가 [0,1] 밖으로 나간 경우 각 끝점에 대해 s 재계산
    s_at_t0 = torch.clamp(-c / (a + eps), 0.0, 1.0)
    s_at_t1 = torch.clamp((b - c) / (a + eps), 0.0, 1.0)
    s = torch.where(t0 < 0.0, s_at_t0, torch.where(t0 > 1.0, s_at_t1, s0))
    t = torch.clamp(t0, 0.0, 1.0)
    diff = (p1 + s.unsqueeze(-1) * d1) - (p2 + t.unsqueeze(-1) * d2)
    return torch.sqrt((diff * diff).sum(-1) + eps)


# ============================================================
# 전체 보상 (정렬)
# ============================================================
@dataclass
class RewardCfg:
    w_align: float = 3.0                    # 정렬 보상 전체 배율
    align: AlignmentRewardCfg = field(default_factory=AlignmentRewardCfg)
    w_act_rate: float = 0.5                 # 행동 변화(가속) 비용
    w_act_rate_wrist: float = 0.1           # 손목 행동 변화(가속) 비용 (손목만 따로, 나머지 관절은 w_act_rate)
    w_vel: float = 0.03                     # 허리 속도 비용
    w_vel_yaw: float = 0.015                # 어깨 yaw 속도 비용 
    w_hit: float = 5.0                      # 타격 성공 보상: 음표를 매칭 범위 안에서 담당 손이 위에서 쳤을 때 한 번 (× 시간 오차 점수)
    hit_sigma_s: float = 0.075              # 타격 성공 시간 허용폭 σ_t [s]: 오차 60 ms면 0.53, 100 ms면 0.17, 150 ms(매칭 범위 끝)면 0.02
    w_miss: float = 2.0                     # 놓침 패널티: 뒤쪽 매칭 범위가 끝날 때까지 못 친 음표마다 한 번
    w_wrong: float = 1.5                    # 잘못 침 패털티: 범위 밖·두 번 치기·다른 손 타격 + 밑면·옆면 접촉, 사건마다 한 번
    w_self: float = 2.5                     # 자기 충돌 패널티: 왼팔–오른팔 (상완·전완·손목/스틱) 어느 조합이든 닿아 있는 스텩마다
    w_press: float = 0.05                   # 얹어 두기 패널티: 연속 접촉이 press_grace_s 를 넘으면 스텝마다 (손·드럼별, 그 스텝 중 넘은 비율만큼)
    w_proximity: float = 1.5                # 근접 패널티: 손별 다음 음표 드럼 조준점까지 거리² × exp(-k × 남은 시간), 스텝마다
    w_progress: float = 4.0                 # 진척 보상 : 이번 스텝에 조준점까지 거리²가 줄어든 만큼 (멀어지면 벌)
    k_time_to_hit: float = 3.0              # 근접 패널티 시간 감쇠: 남은 시간(0~1, 미리보기 범위로 정규화)이 짧을수록 커짐
    aim_offset: float = 0.04                # [m] 조준점 = 드럼 윗면 중심에서 x로 자기 어깨 쪽 (왼손 -x, 오른손 +x)
    w_impact_vel: float = 2.0               # 세게 치기 보상 : 맞힌 타격의 내려치는 속도 / impact_vel_max, 음표마다 한 번 (상한 없음)
    impact_vel_max: float = 1.0             # [m/s] 세게 치기 정규화 기준
    w_wrist_vel: float = 0.75               # 손목 쓰기 보상: 맞힌 타격의 접촉 직전 손목 각속도 [rad/s] (내려치는 방향 +, 위로 젖히면 -), 음표마다 한 번
    w_wrist_drop: float = 5.0               # 손목 내려치기 보상: 맞힌 타격의 내려친 폭 Δθ 가 실기 목표 폭 Δθ* 에 가까울수록 (삼각형 점수 0~1), 음표마다 한 번
    wrist_stay_deg: float = 20.0            # [deg] 실기 손목 대기 각도 (목표 폭 Δθ* = 대기 + L(T), 닿는 각도 0° 가정)
    # 스틱 거리 패널티: d = 두 스틱 선분 (손목 링크 원점 -> 스틱 끝) 사이 거리, 성공률 램프가 켜진 만큼만 (0 ~ 최대)
    stick_contact_threshold: float = 0.025  # [m] 접촉항: d 가 이보다 가까우면 스텝마다 -w × (threshold - d), 타격 중에도 켜짐
    w_stick_contact_max: float = 40.0       # 접촉항 최대 가중치 (램프 1일 때)
    stick_gap_range: float = 0.08           # [m] 접근 밴드: d 가 이보다 가까우면 스텝마다 -w × (range - d), 타격 하강 중이면 면제
    w_stick_gap_max: float = 30.0           # 접근 밴드 최대 가중치 (램프 1일 때)
    gap_exempt_radius: float = 0.08         # [m] 밴드 면제: 어느 손이든 팁이 드럼 윗면 중심에서 xy 로 이 반경 안이고
    gap_exempt_vz: float = 1.0              # [m/s] 이 속도 이상으로 내려가는 중이면 그 스텝은 밴드 면제
    stick_ramp_start: float = 0.70          # 램프 시작 성공률 (EMA): 이보다 낮으면 스틱 거리 패널티 0
    stick_ramp_full: float = 0.75           # 램프 끝 성공률 (EMA): 이 이상이면 최대 가중치. 한 번 오른 램프는 내려가지 않음
    stick_ramp_ema_beta: float = 0.9        # 성공률 EMA 평활 (stick_ramp_interval 마다 갱신, 시정수 약 10번 = 1000 스텝)
    stick_ramp_interval: int = 100          # [스텝] 램프 갱신 주기: 이 동안 전체 env 맞힌 음표 / (맞힘 + 놓침)



class RewardComputer:
    def __init__(
            self,
            device: torch.device | str,
            cfg: RewardCfg,
            env: EnvRuntimeSpec,
            joint_names: list,
            shoulder_z: float,
            wrist_hit: torch.Tensor,
    ):
        self.cfg = cfg
        self.alignment = AlignmentReward(device, cfg.align, env, joint_names, shoulder_z)
        self.wrist_hit = wrist_hit                                                             # (M, 2) 드럼별 실기 타격 손목 각도 [rad] [왼손, 오른손] (json, 손목 대기 패널티용)
        self.arm_cols = torch.tensor([[0, 1]], device=device)                                  # (1, 2) wrist_hit 열 [왼손, 오른손]
        self.j_wrist = [joint_names.index("left_wrist"), joint_names.index("right_wrist")]    # 손목 [왼, 오른] (손목 대기 패널티용)
        self.prev_a = torch.zeros((env.num_envs, len(joint_names)), device=device)  # 직전 스텝 행동 (행동 변화 비용용)
        self.act_rate_w = torch.tensor([cfg.w_act_rate_wrist if "wrist" in n else cfg.w_act_rate for n in joint_names], device=device)   # (9,) 관절별 행동 변화 비용 가중치 (손목만 w_act_rate_wrist)
        self.j_waist = joint_names.index("waist_joint")                              # 허리 관절 인덱스 (허리 속도 비용용)
        self.j_yaw = [joint_names.index("right_shoulder_1"), joint_names.index("left_shoulder_1")]   # 어깨 yaw [오른, 왼] (yaw 속도 비용용)
        self.env_arange = torch.arange(env.num_envs, device=device)
        self.prev_tip = torch.zeros((env.num_envs, 2, 3), device=device)                       # 직전 스텝 팁 위치 [왼손, 오른손] (진척 보상용)
        self.has_prev_tip = torch.zeros(env.num_envs, dtype=torch.bool, device=device)         # 리셋 직후 첫 스텝은 직전 위치 없음 -> 진척 0
        self.aim_sign = torch.tensor([-1.0, 1.0], device=device).view(1, 2)                    # 조준 오프셋 x 방향 [왼손 -x, 오른손 +x]
        self.stick_ramp = 0.0                                                                  # 스틱 거리 패널티 램프 (0~1, 한 번 오르면 유지)
        self.success_ema = 0.0                                                                 # 램프용 성공률 EMA
        self.ramp_n_matched = torch.zeros((), device=device)                                   # 램프 갱신 주기 동안 맞힌 음표 수 (전체 env)
        self.ramp_n_notes = torch.zeros((), device=device)                                     # 같은 동안 맞힘 + 놓침
        self.ramp_count = 0                                                                    # compute 호출 수 (갱신 주기 판단)

    def reset(self, env_ids: torch.Tensor, drum_pos: torch.Tensor, init_drum: torch.Tensor):
        self.alignment.reset(env_ids=env_ids, drum_pos=drum_pos, init_drum=init_drum)
        self.prev_a[env_ids] = 0.0
        self.has_prev_tip[env_ids] = False

    def compute(
            self,
            hit_per_arm: torch.Tensor,
            joint_pos: torch.Tensor,
            joint_vel: torch.Tensor,
            drum_pos: torch.Tensor,
            arm_drum: torch.Tensor,
            arm_t: torch.Tensor,
            arm_valid: torch.Tensor,
            actions: torch.Tensor,
            hit: HitResult,
            self_contact: torch.Tensor,
            tip_pos: torch.Tensor,
            arm_matched: torch.Tensor,
            wrist_pos: torch.Tensor,
            tip_vel: torch.Tensor,
            waist_q: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        # hit_per_arm: (N, 2, M) 이번 스텝 타격 (가상 타격) -> 손별 직전 드럼 갱신용
        # joint_pos:   (N, 9) 로봇 좌표계 관절각
        # joint_vel:   (N, 9) 로봇 좌표계 관절 속도 [rad/s] (허리 속도 비용용)
        # drum_pos:    (N, M, 3) 드럼 윗면 중심 (env 좌표)
        # arm_drum:    (N, 2) 플래너가 배정한 손별 다음 음표 드럼 [왼손, 오른손]
        # arm_t:       (N, 2) 손별 다음 음표까지 남은 시간 (0~1, 없으면 1)
        # arm_valid:   (N, 2) 손별 다음 음표 있음
        # actions:     (N, 9) 이번 스텝 행동 (-1 ~ 1, = 관절 목표 속도 / 배율)
        # hit:         실제 접촉 타격 판정 + 악보 매칭 결과 (HitDetector.step, 타격 보상용)
        # self_contact: (N, 3, 3) 자기 충돌 [왼 상완, 왼 전완, 왼 손목] x [오른 상완, 오른 전완, 오른 손목], 이번 스텝 닿았으면 True
        # tip_pos:     (N, 2, 3) 스틱 끝 위치 [왼손, 오른손] (env 좌표, 근접·진척 보상용)
        # arm_matched: (N, 2) 손별 다음 음표를 이미 맞힘 (일찍 맞힌 뒤 음표 시각까지 근접·진척 끔)
        # wrist_pos:   (N, 2, 3) 손목 링크 원점 [왼손, 오른손] (env 좌표, 스틱 선분 시작, 스틱 거리 패널티용)
        # tip_vel:     (N, 2, 3) 스틱 끝 속도 [왼손, 오른손] [m/s] (접근 밴드 타격 하강 면제 판단용)
        # waist_q:     (N,) 양자화된 허리 q0 (어깨 yaw 끝점 θk* 계산용, None = joint_pos 의 q0)
        align, align_log = self.alignment.compute(
            joint_pos=joint_pos,
            drum_pos=drum_pos,
            arm_drum=arm_drum,
            arm_t=arm_t,
            arm_valid=arm_valid,
            hit_per_arm=hit_per_arm,
            waist_q=waist_q,
        )
        r_align = self.cfg.w_align * align

        # 행동 변화 비용 (모든 관절): 행동 = 목표 속도라서 스텝 사이 변화 = 가속 -> 갑자기 출발·정지하면 비쌈
        # r_act_rate = -self.cfg.w_act_rate * ((actions - self.prev_a) ** 2).sum(dim=-1)
        r_act_rate = -(self.act_rate_w * (actions - self.prev_a) ** 2).sum(dim=-1)
        self.prev_a = actions.clone()

        r_vel = -self.cfg.w_vel * (joint_vel[:, self.j_waist] - self.alignment.ref_vel).abs()
        r_vel_yaw = -self.cfg.w_vel_yaw * (joint_vel[:, self.j_yaw] - self.alignment.ref_yaw_vel).abs().sum(dim=1)

        # 타격 (실제 접촉 판정): 성공은 시간 오차 점수만큼, 놓침·잘못 침은 사건마다(드럼별 합)
        r_hit = self.cfg.w_hit * (hit.matched.float() * torch.exp(-(hit.time_error / self.cfg.hit_sigma_s) ** 2)).sum(dim=-1)
        r_miss = -self.cfg.w_miss * hit.missed.float().sum(dim=-1)
        r_wrong = -self.cfg.w_wrong * (hit.wrong_hit.float() + hit.bad_contact.float()).sum(dim=-1)
        r_press = -self.cfg.w_press * hit.press.sum(dim=(1, 2))                            # 얹어 두기 (손·드럼 합)

        # 근접·진척 (옛 보상 f03b27b, 손별): 플래너가 배정한 손별 다음 음표 드럼의 조준점으로 팁을 당김. 다음 음표 없는 손은 0
        aim = drum_pos[self.env_arange[:, None], arm_drum]                                 # (N, 2, 3) 손별 다음 음표 드럼 윗면 중심
        aim[..., 0] = aim[..., 0] + self.aim_sign * self.cfg.aim_offset                    # 자기 어깨 쪽으로 조준
        # on = arm_valid.float()                                                             # (N, 2)
        on = (arm_valid & ~arm_matched).float()                                            # (N, 2) 다음 음표 있고 아직 안 맞힘
        d2_now = ((tip_pos - aim) ** 2).sum(dim=-1)                                        # (N, 2) 지금 팁 -> 조준점 거리²
        d2_prev = ((self.prev_tip - aim) ** 2).sum(dim=-1)                                 # (N, 2) 직전 팁 -> 지금 조준점 (목표가 바뀌어도 튀지 않게)
        r_proximity = -self.cfg.w_proximity * (torch.exp(-self.cfg.k_time_to_hit * arm_t) * d2_now * on).sum(dim=-1)
        # r_proximity = -self.cfg.w_proximity * (torch.exp(-self.cfg.k_time_to_hit * arm_t) * d2_now_xy * on).sum(dim=-1)
        r_progress = self.cfg.w_progress * ((d2_prev - d2_now) * on).sum(dim=-1) * self.has_prev_tip.float()
        self.prev_tip = tip_pos.clone()
        self.has_prev_tip[:] = True

        # 세게 치기 (옛 보상 f03b27b): 맞힌 타격의 내려치는 속도에 비례 (드럼별 합)
        r_impact = self.cfg.w_impact_vel * (hit.matched.float() * hit.matched_speed.clamp(min=0.0)).sum(dim=-1) / self.cfg.impact_vel_max

        # 손목 쓰기: 맞힌 타격의 접촉 직전 손목 각속도에 비례 (내려치는 방향 +, 위로 젖히면 패널티, 드럼별 합)
        # r_wrist = self.cfg.w_wrist_vel * (hit.matched.float() * hit.matched_wrist_vel).sum(dim=-1)

        # 손목 내려치기 (실기 state_motion_generator.cpp): 목표 폭 Δθ* = 대기 20° + L(T), L(T) = 10° + 40°×T (T < 0.5 s), 30° (T >= 0.5 s)
        T_note = hit.matched_T
        drop_target = torch.deg2rad(self.cfg.wrist_stay_deg + torch.where(T_note < 0.5, 10.0 + 40.0 * T_note, torch.full_like(T_note, 30.0)))   # (N, M) Δθ* [rad]
        drop_score = (1.0 - (hit.matched_wrist_drop - drop_target).abs() / drop_target).clamp(0.0, 1.0)                                        # (N, M)
        r_wrist_drop = self.cfg.w_wrist_drop * (hit.matched.float() * drop_score).sum(dim=-1)

        any_self = self_contact.flatten(1).any(dim=1)                                      # (N,) 왼팔–오른팔 어느 조합이든 닿음
        r_self = -self.cfg.w_self * any_self.float()                                       # 자기 충돌 (닿아 있으면 스텝마다)

        # 스틱 거리 패널티 (옛 보상 f03b27b): 램프 = 성공률 EMA 가 stick_ramp_start -> stick_ramp_full 을 지나며 0 -> 1 (한 번 오르면 유지)
        self.ramp_n_matched += hit.matched.sum()
        self.ramp_n_notes += hit.matched.sum() + hit.missed.sum()
        self.ramp_count += 1
        if self.ramp_count % self.cfg.stick_ramp_interval == 0:
            succ = (self.ramp_n_matched / self.ramp_n_notes.clamp(min=1.0)).item()
            beta = self.cfg.stick_ramp_ema_beta
            self.success_ema = beta * self.success_ema + (1.0 - beta) * succ
            ramp = (self.success_ema - self.cfg.stick_ramp_start) / max(self.cfg.stick_ramp_full - self.cfg.stick_ramp_start, 1e-6)
            self.stick_ramp = max(self.stick_ramp, min(max(ramp, 0.0), 1.0))
            self.ramp_n_matched.zero_()
            self.ramp_n_notes.zero_()
        stick_dist = _segment_distance(wrist_pos[:, 0], tip_pos[:, 0], wrist_pos[:, 1], tip_pos[:, 1])   # (N,) 두 스틱 선분 사이 거리 [m]
        # 접촉항: 접촉 임계 안이면 상시 (타격 중에도)
        r_stick_contact = -self.cfg.w_stick_contact_max * self.stick_ramp * (self.cfg.stick_contact_threshold - stick_dist).clamp(min=0.0)
        # 접근 밴드: 어느 손이든 드럼 근처에서 일정 속도 이상 하강 중 (strike_phase) 이면 그 스텝은 면제
        d2_td = ((tip_pos[:, :, None, 0:2] - drum_pos[:, None, :, 0:2]) ** 2).sum(dim=-1)                 # (N, 2, M) 팁 -> 드럼 윗면 중심 xy 거리²
        near_drum = d2_td.min(dim=-1).values < self.cfg.gap_exempt_radius ** 2                            # (N, 2)
        descending = tip_vel[:, :, 2] < -self.cfg.gap_exempt_vz                                           # (N, 2)
        strike_phase = (near_drum & descending).any(dim=1)                                                # (N,)
        r_stick_gap = -self.cfg.w_stick_gap_max * self.stick_ramp * (self.cfg.stick_gap_range - stick_dist).clamp(min=0.0) * (1.0 - strike_phase.float())

        # reward = r_align + r_act_rate + r_vel + r_vel_yaw + r_hit + r_miss + r_wrong + r_press + r_self + r_proximity + r_progress + r_impact + r_wrist_drop + r_stick_contact + r_stick_gap
        reward = r_align + r_act_rate + r_vel + r_vel_yaw + r_hit + r_miss + r_wrong + r_press + r_self + r_proximity + r_progress + r_impact + r_wrist_drop + r_stick_contact + r_stick_gap
        log_terms = {
            "rew_total": reward,
            "rew_align": r_align,
            "rew_act_rate": r_act_rate,
            "rew_vel": r_vel,
            "rew_vel_yaw": r_vel_yaw,
            "rew_hit": r_hit,
            "rew_miss": r_miss,
            "rew_wrong": r_wrong,
            "rew_press": r_press,
            "rew_proximity": r_proximity,
            "rew_progress": r_progress,
            "rew_impact": r_impact,
            # "rew_wrist": r_wrist,
            "rew_wrist_drop": r_wrist_drop,
            "n_matched": hit.matched.float().sum(dim=-1),       # 이번 스텝 맞힌 음표 수
            "n_missed": hit.missed.float().sum(dim=-1),         # 이번 스텝 놓친 음표 수
            "n_wrong": hit.wrong_hit.float().sum(dim=-1),       # 이번 스텝 잘못 친 타격 수 (범위 밖·두 번·다른 손)
            "n_bad": hit.bad_contact.float().sum(dim=-1),       # 이번 스텝 밑면·옆면 접촉 수
            "n_press": (hit.press > 0).float().sum(dim=(1, 2)), # 이번 스텝 대고 있는 (손, 드럼) 수
            "rew_self": r_self,
            "n_self": any_self.float(),                          # 이번 스텝 자기 충돌 (0/1)
            "rew_stick_contact": r_stick_contact,
            "rew_stick_gap": r_stick_gap,
            "n_stick_contact": (stick_dist < self.cfg.stick_contact_threshold).float(),   # 이번 스텝 두 스틱이 접촉 임계 안 (0/1)
            "n_stick_band": (stick_dist < self.cfg.stick_gap_range).float(),              # 이번 스텝 두 스틱이 밴드 안 (0/1)
            "strike_phase": strike_phase.float(),                # 이번 스텝 밴드 면제 (어느 손이든 타격 하강 중, 0/1)
            "stick_ramp": torch.full_like(stick_dist, self.stick_ramp),                   # 스틱 거리 패널티 램프 (0~1)
            "stick_success_ema": torch.full_like(stick_dist, self.success_ema),           # 램프용 성공률 EMA
            # **{f"self_{a}_{b}": self_contact[:, i, j].float()   # 조합별 자기 충돌 [왼 링크]_[오른 링크]
            #    for i, a in enumerate(("upper", "fore", "wrist")) for j, b in enumerate(("upper", "fore", "wrist"))},
            **{f"self_{k}": self_contact[:, i].float()          # 종류별 자기 충돌 (0/1)
               for i, k in enumerate(("arm_arm", "arm_body", "same_arm"))},
            "v_matched_sum": (hit.matched_speed * hit.matched).sum(dim=-1),            # 맞힌 타격 내려치는 속도 합 [m/s] (÷ n_matched = 평균)
            "w_matched_sum": (hit.matched_wrist_vel * hit.matched).sum(dim=-1),        # 맞힌 타격 손목 각속도 합 [rad/s], 내려치는 방향 + (÷ n_matched = 평균)
            "drop_deg_matched_sum": torch.rad2deg(hit.matched_wrist_drop * hit.matched).sum(dim=-1),   # 맞힌 타격 내려친 폭 합 [deg] (÷ n_matched = 평균)
            "drop_ratio_matched_sum": (hit.matched_wrist_drop / drop_target * hit.matched).sum(dim=-1), # 맞힌 타격 Δθ/Δθ* 합 (÷ n_matched = 평균, 1 = 실기 폭)
            **align_log,
        }
        return reward, log_terms

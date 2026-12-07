"""
보상 계산 (허리·어깨 정렬, 타격 없이 학습하는 실험)

정렬    w_align × (허리·어깨 yaw 기준 궤적 추종). 목표·기준 궤적은 alignment_command.py (AlignmentTarget 을 받음)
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

from .alignment_command import AlignmentTarget
from .stick_hit_detector import StickHits
from .score_matcher import ScoreResult


# ============================================================
# 정렬 보상 (허리·어깨 yaw): 정렬 목표 (alignment_command.py AlignmentTarget) 의 기준 궤적을 따라가는지
#   보상 -exp(-k_time·t) × [w_waist·|θ0_d - q0| + w_yaw·(|θ1_d - q1| + |θ2_d - q2|)]
# ============================================================

@dataclass
class AlignmentRewardCfg:
    w_waist: float = 1.0            # 허리 항 가중치
    w_yaw: float = 0.5              # 어깨 yaw 항 가중치 (허리만 학습: 어깨 고정이라 0, 원래 3.0)
    k_time: float = 0.0             # 시간 가중 exp(-k_time × t)


class AlignmentReward:
    def __init__(self, cfg: AlignmentRewardCfg, joint_names: list, device):
        self.cfg = cfg
        self.j_waist = joint_names.index("waist_joint")
        self.j_yaw = torch.tensor([joint_names.index("right_shoulder_1"), joint_names.index("left_shoulder_1")], device=device)   # [오른, 왼] (yaw_ref 순서), GPU 인덱스 (list 로 인덱싱하면 호출마다 CPU->GPU 복사 = 동기화)

    def compute(self, target: AlignmentTarget, joint_pos: torch.Tensor) -> tuple[torch.Tensor, dict]:
        # target: 이번 스텝 정렬 목표, joint_pos: (N, 9) 로봇 좌표계 관절각 (ctrl 관절 순서)
        e_waist = self._wrap(target.waist_ref - joint_pos[:, self.j_waist]).abs()           # |θ0_d − q0|
        e_yaw = self._wrap(target.yaw_ref - joint_pos[:, self.j_yaw]).abs().sum(dim=1)      # |θ1_d − q1| + |θ2_d − q2|
        reward = -torch.exp(-self.cfg.k_time * target.t) * (self.cfg.w_waist * e_waist + self.cfg.w_yaw * e_yaw)
        log_terms = {
            "align_waist_err_deg": torch.rad2deg(e_waist),
            "align_yaw_err_deg": torch.rad2deg(e_yaw / 2),     # 양 어깨 평균
        }
        return reward, log_terms

    @staticmethod
    def _wrap(a: torch.Tensor) -> torch.Tensor:
        # 각도 차이를 -π ~ π 로
        return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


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
    def __init__(self, cfg: RewardCfg, joint_names: list, num_envs: int, device):
        self.cfg = cfg
        self.alignment = AlignmentReward(cfg.align, joint_names, device)
        self.prev_a = torch.zeros((num_envs, len(joint_names)), device=device)  # 직전 스텝 행동 (행동 변화 비용용)
        self.act_rate_w = torch.tensor([cfg.w_act_rate_wrist if "wrist" in n else cfg.w_act_rate for n in joint_names], device=device)   # (9,) 관절별 행동 변화 비용 가중치 (손목만 w_act_rate_wrist)
        self.j_waist = joint_names.index("waist_joint")                              # 허리 관절 인덱스 (허리 속도 비용용)
        self.j_yaw = torch.tensor([joint_names.index("right_shoulder_1"), joint_names.index("left_shoulder_1")], device=device)   # 어깨 yaw [오른, 왼] (yaw 속도 비용용), GPU 인덱스 (list 로 인덱싱하면 호출마다 CPU->GPU 복사 = 동기화)
        self.env_arange = torch.arange(num_envs, device=device)
        self.prev_tip = torch.zeros((num_envs, 2, 3), device=device)                       # 직전 스텝 팁 위치 [왼손, 오른손] (진척 보상용)
        self.has_prev_tip = torch.zeros(num_envs, dtype=torch.bool, device=device)         # 리셋 직후 첫 스텝은 직전 위치 없음 -> 진척 0
        self.aim_sign = torch.tensor([-1.0, 1.0], device=device).view(1, 2)                    # 조준 오프셋 x 방향 [왼손 -x, 오른손 +x]
        # 램프 상태는 GPU 텐서 (CPU 로 읽으면 동기화). float64 = 예전 파이썬 float 계산과 같은 값
        self.stick_ramp = torch.zeros((), dtype=torch.float64, device=device)                 # 스틱 거리 패널티 램프 (0~1, 한 번 오르면 유지)
        self.success_ema = torch.zeros((), dtype=torch.float64, device=device)                # 램프용 성공률 EMA
        self.ramp_n_matched = torch.zeros((), device=device)                                   # 램프 갱신 주기 동안 맞힌 음표 수 (전체 env)
        self.ramp_n_notes = torch.zeros((), device=device)                                     # 같은 동안 맞힘 + 놓침
        self.ramp_count = torch.zeros((), dtype=torch.long, device=device)                    # compute 호출 수 (갱신 주기 판단)

    def reset(self, env_ids: torch.Tensor):
        self.prev_a[env_ids] = 0.0
        self.has_prev_tip[env_ids] = False

    def compute(
            self,
            align: AlignmentTarget,
            joint_pos: torch.Tensor,
            joint_vel: torch.Tensor,
            drum_pos: torch.Tensor,
            arm_drum: torch.Tensor,
            arm_t: torch.Tensor,
            arm_valid: torch.Tensor,
            actions: torch.Tensor,
            hits: StickHits,
            score: ScoreResult,
            self_contact: torch.Tensor,
            tip_pos: torch.Tensor,
            arm_matched: torch.Tensor,
            wrist_pos: torch.Tensor,
            tip_vel: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        # align:       이번 스텝 정렬 목표 (AlignmentCommand.update)
        # joint_pos:   (N, 9) 로봇 좌표계 관절각
        # joint_vel:   (N, 9) 로봇 좌표계 관절 속도 [rad/s] (허리 속도 비용용)
        # drum_pos:    (N, M, 3) 드럼 윗면 중심 (env 좌표)
        # arm_drum:    (N, 2) 플래너가 배정한 손별 다음 음표 드럼 [왼손, 오른손]
        # arm_t:       (N, 2) 손별 다음 음표까지 남은 시간 (0~1, 없으면 1)
        # arm_valid:   (N, 2) 손별 다음 음표 있음
        # actions:     (N, 9) 이번 스텝 행동 (-1 ~ 1, = 관절 목표 속도 / 배율)
        # hits:        스틱 타격 (StickHitDetector.step: 잘못된 접촉, 얹어 두기)
        # score:       악보 채점 (ScoreMatcher.step: 맞힘, 놓침, 잘못 침, 맞힌 타격 상태)
        # self_contact: (N, 3) 자기 충돌 [왼팔–오른팔, 팔–몸통, 같은 팔], 이번 스텝 닿았으면 True
        # tip_pos:     (N, 2, 3) 스틱 끝 위치 [왼손, 오른손] (env 좌표, 근접·진척 보상용)
        # arm_matched: (N, 2) 손별 다음 음표를 이미 맞힘 (일찍 맞힌 뒤 음표 시각까지 근접·진척 끔)
        # wrist_pos:   (N, 2, 3) 손목 링크 원점 [왼손, 오른손] (env 좌표, 스틱 선분 시작, 스틱 거리 패널티용)
        # tip_vel:     (N, 2, 3) 스틱 끝 속도 [왼손, 오른손] [m/s] (접근 밴드 타격 하강 면제 판단용)
        align_err, align_log = self.alignment.compute(align, joint_pos)
        r_align = self.cfg.w_align * align_err

        # 행동 변화 비용 (모든 관절): 행동 = 목표 속도라서 스텝 사이 변화 = 가속 -> 갑자기 출발·정지하면 비쌈
        r_act_rate = -(self.act_rate_w * (actions - self.prev_a) ** 2).sum(dim=-1)
        self.prev_a.copy_(actions)

        r_vel = -self.cfg.w_vel * (joint_vel[:, self.j_waist] - align.waist_vel_ref).abs()
        r_vel_yaw = -self.cfg.w_vel_yaw * (joint_vel[:, self.j_yaw] - align.yaw_vel_ref).abs().sum(dim=1)

        # 타격 (실제 접촉 판정): 성공은 시간 오차 점수만큼, 놓침·잘못 침은 사건마다(드럼별 합)
        r_hit = self.cfg.w_hit * (score.matched.float() * torch.exp(-(score.time_error / self.cfg.hit_sigma_s) ** 2)).sum(dim=-1)
        r_miss = -self.cfg.w_miss * score.missed.float().sum(dim=-1)
        r_wrong = -self.cfg.w_wrong * (score.wrong_hit.float() + hits.bad_contact.float()).sum(dim=-1)
        r_press = -self.cfg.w_press * hits.press.sum(dim=(1, 2))                            # 얹어 두기 (손·드럼 합)

        # 근접·진척 (옛 보상 f03b27b, 손별): 플래너가 배정한 손별 다음 음표 드럼의 조준점으로 팁을 당김. 다음 음표 없는 손은 0
        aim = drum_pos[self.env_arange[:, None], arm_drum]                                 # (N, 2, 3) 손별 다음 음표 드럼 윗면 중심
        aim[..., 0] = aim[..., 0] + self.aim_sign * self.cfg.aim_offset                    # 자기 어깨 쪽으로 조준
        on = (arm_valid & ~arm_matched).float()                                            # (N, 2) 다음 음표 있고 아직 안 맞힘
        d2_now = ((tip_pos - aim) ** 2).sum(dim=-1)                                        # (N, 2) 지금 팁 -> 조준점 거리²
        d2_prev = ((self.prev_tip - aim) ** 2).sum(dim=-1)                                 # (N, 2) 직전 팁 -> 지금 조준점 (목표가 바뀌어도 튀지 않게)
        r_proximity = -self.cfg.w_proximity * (torch.exp(-self.cfg.k_time_to_hit * arm_t) * d2_now * on).sum(dim=-1)
        r_progress = self.cfg.w_progress * ((d2_prev - d2_now) * on).sum(dim=-1) * self.has_prev_tip.float()
        self.prev_tip.copy_(tip_pos)
        self.has_prev_tip[:] = True

        # 세게 치기 (옛 보상 f03b27b): 맞힌 타격의 내려치는 속도에 비례 (드럼별 합)
        r_impact = self.cfg.w_impact_vel * (score.matched.float() * score.matched_speed.clamp(min=0.0)).sum(dim=-1) / self.cfg.impact_vel_max

        # 손목 내려치기 (실기 state_motion_generator.cpp): 목표 폭 Δθ* = 대기 20° + L(T), L(T) = 10° + 40°×T (T < 0.5 s), 30° (T >= 0.5 s)
        T_note = score.matched_T
        drop_target = torch.deg2rad(self.cfg.wrist_stay_deg + torch.where(T_note < 0.5, 10.0 + 40.0 * T_note, torch.full_like(T_note, 30.0)))   # (N, M) Δθ* [rad]
        drop_score = (1.0 - (score.matched_wrist_drop - drop_target).abs() / drop_target).clamp(0.0, 1.0)                                        # (N, M)
        r_wrist_drop = self.cfg.w_wrist_drop * (score.matched.float() * drop_score).sum(dim=-1)

        any_self = self_contact.flatten(1).any(dim=1)                                      # (N,) 왼팔–오른팔 어느 조합이든 닿음
        r_self = -self.cfg.w_self * any_self.float()                                       # 자기 충돌 (닿아 있으면 스텝마다)

        # 스틱 거리 패널티 (옛 보상 f03b27b): 램프 = 성공률 EMA 가 stick_ramp_start -> stick_ramp_full 을 지나며 0 -> 1 (한 번 오르면 유지)
        self.ramp_n_matched += score.matched.sum()
        self.ramp_n_notes += score.matched.sum() + score.missed.sum()
        self.ramp_count += 1
        upd = self.ramp_count % self.cfg.stick_ramp_interval == 0                          # 갱신 주기 (분기 대신 where: 동기화 없음)
        succ = (self.ramp_n_matched / self.ramp_n_notes.clamp(min=1.0)).double()
        beta = self.cfg.stick_ramp_ema_beta
        torch.where(upd, beta * self.success_ema + (1.0 - beta) * succ, self.success_ema, out=self.success_ema)
        ramp = (self.success_ema - self.cfg.stick_ramp_start) / max(self.cfg.stick_ramp_full - self.cfg.stick_ramp_start, 1e-6)
        torch.where(upd, torch.maximum(self.stick_ramp, ramp.clamp(0.0, 1.0)), self.stick_ramp, out=self.stick_ramp)
        self.ramp_n_matched.masked_fill_(upd, 0.0)
        self.ramp_n_notes.masked_fill_(upd, 0.0)
        stick_dist = self._segment_distance(wrist_pos[:, 0], tip_pos[:, 0], wrist_pos[:, 1], tip_pos[:, 1])   # (N,) 두 스틱 선분 사이 거리 [m]
        # 접촉항: 접촉 임계 안이면 상시 (타격 중에도)
        r_stick_contact = -self.cfg.w_stick_contact_max * self.stick_ramp * (self.cfg.stick_contact_threshold - stick_dist).clamp(min=0.0)
        # 접근 밴드: 어느 손이든 드럼 근처에서 일정 속도 이상 하강 중 (strike_phase) 이면 그 스텝은 면제
        d2_td = ((tip_pos[:, :, None, 0:2] - drum_pos[:, None, :, 0:2]) ** 2).sum(dim=-1)                 # (N, 2, M) 팁 -> 드럼 윗면 중심 xy 거리²
        near_drum = d2_td.min(dim=-1).values < self.cfg.gap_exempt_radius ** 2                            # (N, 2)
        descending = tip_vel[:, :, 2] < -self.cfg.gap_exempt_vz                                           # (N, 2)
        strike_phase = (near_drum & descending).any(dim=1)                                                # (N,)
        r_stick_gap = -self.cfg.w_stick_gap_max * self.stick_ramp * (self.cfg.stick_gap_range - stick_dist).clamp(min=0.0) * (1.0 - strike_phase.float())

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
            "rew_wrist_drop": r_wrist_drop,
            "n_matched": score.matched.float().sum(dim=-1),       # 이번 스텝 맞힌 음표 수
            "n_missed": score.missed.float().sum(dim=-1),         # 이번 스텝 놓친 음표 수
            "n_wrong": score.wrong_hit.float().sum(dim=-1),       # 이번 스텝 잘못 친 타격 수 (범위 밖·두 번·다른 손)
            "n_bad": hits.bad_contact.float().sum(dim=-1),       # 이번 스텝 밑면·옆면 접촉 수
            "n_press": (hits.press > 0).float().sum(dim=(1, 2)), # 이번 스텝 대고 있는 (손, 드럼) 수
            "rew_self": r_self,
            "n_self": any_self.float(),                          # 이번 스텝 자기 충돌 (0/1)
            "rew_stick_contact": r_stick_contact,
            "rew_stick_gap": r_stick_gap,
            "n_stick_contact": (stick_dist < self.cfg.stick_contact_threshold).float(),   # 이번 스텝 두 스틱이 접촉 임계 안 (0/1)
            "n_stick_band": (stick_dist < self.cfg.stick_gap_range).float(),              # 이번 스텝 두 스틱이 밴드 안 (0/1)
            "strike_phase": strike_phase.float(),                # 이번 스텝 밴드 면제 (어느 손이든 타격 하강 중, 0/1)
            "stick_ramp": self.stick_ramp.float().expand_as(stick_dist),                 # 스틱 거리 패널티 램프 (0~1)
            "stick_success_ema": self.success_ema.float().expand_as(stick_dist),         # 램프용 성공률 EMA
            **{f"self_{k}": self_contact[:, i].float()          # 종류별 자기 충돌 (0/1)
               for i, k in enumerate(("arm_arm", "arm_body", "same_arm"))},
            "v_matched_sum": (score.matched_speed * score.matched).sum(dim=-1),            # 맞힌 타격 내려치는 속도 합 [m/s] (÷ n_matched = 평균)
            "w_matched_sum": (score.matched_wrist_vel * score.matched).sum(dim=-1),        # 맞힌 타격 손목 각속도 합 [rad/s], 내려치는 방향 + (÷ n_matched = 평균)
            "drop_deg_matched_sum": torch.rad2deg(score.matched_wrist_drop * score.matched).sum(dim=-1),   # 맞힌 타격 내려친 폭 합 [deg] (÷ n_matched = 평균)
            "drop_ratio_matched_sum": (score.matched_wrist_drop / drop_target * score.matched).sum(dim=-1), # 맞힌 타격 Δθ/Δθ* 합 (÷ n_matched = 평균, 1 = 실기 폭)
            **align_log,
        }
        return reward, log_terms

    @staticmethod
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

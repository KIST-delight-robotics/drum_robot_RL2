"""
관측 (actor 입력 114차원): 정책 인터페이스 -> 실기 호스트 (obs_builder) 도 같은 식이어야 함, 바꾸면 scripts/deploy/export_policy.py 확인

measured_joint_state  실기에서 받는 관절 값: 엔코더·MIT 양자화 (motor.py), 손목 속도 = 위치 차분
pack                  원시 값 -> 정규화 -> 한 벡터로 묶기 (정규화는 전부 여기)
(측정 잡음은 학습 때만 넣는 흉내라 randomization.py SensorNoise, 잡음 낀 값을 measured_joint_state 에 넣음)
"""

from __future__ import annotations

import torch                                                    # pyright: ignore[reportMissingImports]
import torch.nn.functional as F                                 # pyright: ignore[reportMissingImports]

from isaaclab.utils import configclass                          # pyright: ignore[reportMissingImports]

from .motor import RobotMotors


@configclass
class ObservationCfg:
    joint_vel_scale: float = 5.0        # 관절 속도 정규화 [rad/s] (속도 목표도 같은 값으로)


class ObservationBuilder:
    def __init__(self, cfg: ObservationCfg, obs_dim: int, motors: RobotMotors, num_envs: int, num_drums: int,
                 joint_low: torch.Tensor, joint_high: torch.Tensor, default_drum_pos: torch.Tensor,
                 waist_id: int, yaw_ids: list[int], step_dt: float, device):
        self.motors = motors
        self.num_envs, self.num_drums = num_envs, num_drums
        self.waist_id, self.yaw_ids = waist_id, torch.tensor(yaw_ids, device=device)     # 제어 관절 순서 번호, yaw: # GPU 인덱스 (list 로 인덱싱하면 호출마다 CPU->GPU 복사 = 동기화)
        self.step_dt = step_dt

        M = num_drums
        self.dims = {
            "joint_pos": 9, "joint_vel": 9, "lead": 9,      # 제어 관절, 목표 앞섬 (누적 목표 - 측정 각도)
            "tip": 2 * 3, "hit": 2 * M * 3,                 # 양손 스틱 끝 xyz, 손별 드럼 타격점 xyz
            "arm": 2 * (M + 1),                             # 손별 목표 드럼 one-hot M + 다음 음표까지 남은 시간
            "waist_des": 1, "waist_vel_des": 1,             # 목표 허리 θ0_d, θ̇0_d
            "yaw_des": 2, "yaw_vel_des": 2,                 # 목표 어깨 yaw θ1_d, θ2_d 와 속도
            "last_act": 9,                                  # 직전 행동
        }
        if sum(self.dims.values()) != obs_dim:
            raise RuntimeError("observation space dim mismatch.")

        # 정규화 기준
        self.joint_center = 0.5 * (joint_low + joint_high)
        self.joint_half_range = 0.5 * (joint_high - joint_low) + 1e-6
        self.joint_vel_scale = torch.tensor(cfg.joint_vel_scale, device=device, dtype=torch.float32)
        drum_min = default_drum_pos.min(dim=0).values
        drum_max = default_drum_pos.max(dim=0).values
        self.drum_center = (0.5 * (drum_min + drum_max)).view(1, 1, 3)
        self.drum_half_range = (0.5 * (drum_max - drum_min) + 1e-6).view(1, 1, 3)

        # 속도 피드백 없는 모터(손목)의 속도 = 위치 유한차분 (실기 obs_builder)
        self.diff_ids = torch.tensor(motors.no_vel_feedback_ids, device=device, dtype=torch.long)   # GPU 인덱스 (list 로 인덱싱하면 호출마다 CPU->GPU 복사 = 동기화)
        self.wrist_prev_q = torch.zeros((num_envs, len(self.diff_ids)), device=device)    # 직전 위치
        self.wrist_seeded = torch.zeros((num_envs,), dtype=torch.bool, device=device)  # 리셋 뒤 첫 관측은 손목 속도 0

    def measured_joint_state(self, joint_pos: torch.Tensor, joint_vel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 관절 위치·속도 (N, 9) -> 실기에서 받는 값: 엔코더·MIT 양자화, 손목 속도는 위치 차분
        joint_pos = self.motors.feedback_pos(joint_pos)
        joint_vel = self.motors.feedback_vel(joint_vel)
        if len(self.diff_ids):                                                       # 속도 피드백 없는 모터 (손목): 실기처럼 위치 차분
            wq = joint_pos[:, self.diff_ids]
            wv = torch.where(self.wrist_seeded[:, None], (wq - self.wrist_prev_q) / self.step_dt, torch.zeros_like(wq))   # 실기: 손목 위치 유한차분 (정책 주기)
            joint_vel = joint_vel.clone()
            joint_vel[:, self.diff_ids] = wv
            self.wrist_prev_q.copy_(wq)
            self.wrist_seeded[:] = True
        return joint_pos, joint_vel

    def reset(self, env_ids: torch.Tensor):
        self.wrist_seeded[env_ids] = False      # 손목 속도 유한차분 다시 시작

    def pack(self, joint_pos, joint_vel, target_q, tip_pos, hit_pos, arm_drum, arm_t,
             waist_ref, waist_vel_ref, yaw_ref, yaw_vel_ref, last_action, max_lead) -> torch.Tensor:
        # 원시 값 -> 정규화 -> (N, 114). 칸 순서 = self.dims 순서 (export_policy 와 같음)
        # joint_pos, joint_vel: (N, 9) 측정값 / target_q: (N, 9) 누적 목표 / last_action: (N, 9) / max_lead: (1, 9)
        # tip_pos: (N, 2, 3) / hit_pos: (N, 2, M, 3) env 좌표
        # arm_drum: (N, 2) 손별 목표 드럼 [왼손, 오른손] / arm_t: (N, 2) 다음 음표까지 남은 시간 0~1
        # waist_ref, waist_vel_ref: (N,) 목표 허리 θ0_d [rad], θ̇0_d [rad/s] / yaw_ref, yaw_vel_ref: (N, 2) 목표 어깨 yaw [오른, 왼]
        N, d = self.num_envs, self.dims
        jc, jh, vs = self.joint_center, self.joint_half_range, self.joint_vel_scale
        j0, jy = self.waist_id, self.yaw_ids
        joint_pos_n = torch.clamp((joint_pos - jc) / jh, -1.5, 1.5)
        joint_vel_n = torch.clamp(joint_vel / vs, -10.0, 10.0)
        lead_n = (target_q - joint_pos) / max_lead                                  # -1 ~ 1 (최대 앞섬으로 나눔)
        tip_pos_n = torch.clamp((tip_pos - self.drum_center) / self.drum_half_range, -1.5, 1.5)
        hit_pos_n = torch.clamp((hit_pos - self.drum_center) / self.drum_half_range, -1.5, 1.5)
        arm_next = torch.cat([F.one_hot(arm_drum, self.num_drums).float(), arm_t[..., None]], dim=-1)   # (N, 2, M+1)
        waist_des = ((waist_ref - jc[0, j0]) / jh[0, j0])[:, None]                  # (N, 1) 관절 각도와 같은 정규화
        waist_vel_des_n = torch.clamp(waist_vel_ref[:, None] / vs, -10.0, 10.0)     # 관절 속도와 같은 정규화
        yaw_des = (yaw_ref - jc[0, jy]) / jh[0, jy]                                 # (N, 2)
        yaw_vel_des_n = torch.clamp(yaw_vel_ref / vs, -10.0, 10.0)
        return torch.cat([
            joint_pos_n, joint_vel_n, lead_n,
            tip_pos_n.reshape(N, d["tip"]), hit_pos_n.reshape(N, d["hit"]), arm_next.reshape(N, d["arm"]),
            waist_des, waist_vel_des_n, yaw_des, yaw_vel_des_n, last_action,
        ], dim=-1)

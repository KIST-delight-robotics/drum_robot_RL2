"""
로봇 관절 읽고 쓰기: 시뮬레이터 (USD) 관절각 <-> 로봇 관절각

관절각 좌표 세 가지
  USD 관절각    시뮬레이터 모델 파일의 회전 방향 (robot.data.joint_pos)
  로봇 관절각   USD x 방향 부호 (specs.joint_usd_dir). 정책·관절 제한·IK·보상은 모두 이 좌표  <- 이 파일
  모터각        (로봇 관절각 - 0점) x 모터 방향 (motor.py, 실기 양자화용)
관절 순서 = 제어 관절 9개의 articulation 순서 (find_joints 결과. specs.ctrl_joint_names 적힌 순서와 다를 수 있음)
"""

from __future__ import annotations

import torch                                    # pyright: ignore[reportMissingImports]
from isaaclab.assets import Articulation        # pyright: ignore[reportMissingImports]

from ..specs import RobotSpec


class RobotInterface:
    def __init__(self, robot: Articulation, device):
        self.robot = robot
        self.robot_spec = spec = RobotSpec()

        ids, names = robot.find_joints(spec.ctrl_joint_names)
        if len(ids) != len(spec.ctrl_joint_names):
            raise RuntimeError(f"ctrl_joint_ids mismatch: {len(ids)} (expected {len(spec.ctrl_joint_names)}). names={names}")
        self.ctrl_joint_ids = ids               # 제어 관절 9개의 articulation 번호 (= 제어 관절 순서)
        self.ctrl_joint_index = torch.tensor(ids, device=device)   # GPU 인덱스 (list 로 인덱싱하면 호출마다 CPU->GPU 복사 = 동기화)
        self.ctrl_joint_names = names
        self.body_to_idx = {name: robot.find_bodies(name)[0][0] for name in robot.data.body_names}   # 링크 이름 -> 번호

        # 아래 텐서는 전부 제어 관절 순서 (1, 9)
        def per_joint(values: dict) -> torch.Tensor:
            return torch.tensor([values[n] for n in names], device=device, dtype=torch.float32).unsqueeze(0)
        self.joint_low = per_joint({n: lim[0] for n, lim in spec.joint_limit.items()})    # 관절 제한 (로봇 관절각) [rad]
        self.joint_high = per_joint({n: lim[1] for n, lim in spec.joint_limit.items()})
        self.usd_dir = per_joint(spec.joint_usd_dir)                                       # 로봇 관절각 = USD x usd_dir

    def joint_pos(self) -> torch.Tensor:
        # (N, 9) 로봇 관절각 [rad]
        return self.usd_dir * self.robot.data.joint_pos[:, self.ctrl_joint_index]

    def joint_vel(self) -> torch.Tensor:
        # (N, 9) 로봇 관절 속도 [rad/s]
        return self.usd_dir * self.robot.data.joint_vel[:, self.ctrl_joint_index]

    def to_usd_target(self, q: torch.Tensor) -> torch.Tensor:
        # 로봇 관절각 목표 (N, 9) -> 관절 제한으로 자름 -> USD 관절각 (set_joint_position_target 에 그대로)
        q = torch.max(torch.min(q, self.joint_high), self.joint_low)
        return self.usd_dir * q

    def reset(self, env_ids: torch.Tensor, init_q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 리셋 자세 init_q (n, 9) 로봇 관절각 -> articulation 전체 관절 위치·속도 (USD, write_joint_state_to_sim 에 그대로)
        # 제어 관절이 아닌 관절은 기본 자세, 속도는 0
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_pos[:, self.ctrl_joint_ids] = self.usd_dir * init_q
        joint_vel = torch.zeros_like(self.robot.data.default_joint_vel[env_ids])
        return joint_pos, joint_vel

"""
행동·물리 스텝·보상·관측 계산의 시뮬레이터 입력: 물리 엔진 값을 고정 주소 버퍼에 복사

Isaac Lab 의 robot.data 값 (관절각, 링크 자세·속도) 은 읽을 때 PhysX 에서 새 텐서로 받아 오므로 주소가 매번 바뀜.
CUDA Graph 는 캡처 때의 주소를 다시 읽기만 하므로, Graph 밖에서 read_state / read_wrist_velocity 로 (정책 스텝 시작, 물리 스텝마다, 보상 전, 관측 전) 여기에 복사하고
Graph 안의 계산은 이 버퍼만 읽음
접촉 센서 (DrumContactSensor) 는 history 버퍼를 제자리에서 굴려 주소가 고정이라 복사 없이 그대로 읽음
"""

from __future__ import annotations

import torch                                    # pyright: ignore[reportMissingImports]
from isaaclab.assets import Articulation        # pyright: ignore[reportMissingImports]

from .robot_interface import RobotInterface


class SimInputs:
    def __init__(self, robot: Articulation, robot_interface: RobotInterface, wrist_body_ids: torch.Tensor, num_envs: int, device):
        self.robot = robot
        self.robot_interface = robot_interface
        self.wrist_body_ids = wrist_body_ids                                    # [왼 손목, 오른 손목] 링크 번호 (GPU)
        N, J = num_envs, len(robot_interface.ctrl_joint_ids)
        self.joint_pos = torch.zeros((N, J), device=device)                     # 로봇 관절각 [rad] (제어 관절 순서)
        self.joint_vel = torch.zeros((N, J), device=device)                     # 로봇 관절 속도 [rad/s]
        self.wrist_pos = torch.zeros((N, 2, 3), device=device)                  # 손목 링크 원점 (월드) [왼손, 오른손]
        self.wrist_quat = torch.zeros((N, 2, 4), device=device)                 # 손목 링크 자세 (월드, wxyz)
        self.wrist_com_vel = torch.zeros((N, 2, 3), device=device)              # 손목 질량중심 속도 (월드)
        self.wrist_ang_vel = torch.zeros((N, 2, 3), device=device)              # 손목 각속도 (월드)

    def read_state(self):
        # 관절 상태 + 손목 자세 (행동 전, 물리 스텝마다, 보상 전, 리셋 뒤 관측 전)
        d = self.robot.data
        self.joint_pos.copy_(self.robot_interface.joint_pos())
        self.joint_vel.copy_(self.robot_interface.joint_vel())
        torch.index_select(d.body_pos_w, 1, self.wrist_body_ids, out=self.wrist_pos)
        torch.index_select(d.body_quat_w, 1, self.wrist_body_ids, out=self.wrist_quat)

    def read_wrist_velocity(self):
        # 손목 속도 (물리 스텝마다: 타격 판정용 스틱 끝 속도, 보상 전: 플래너·밴드 면제 입력)
        d = self.robot.data
        torch.index_select(d.body_com_lin_vel_w, 1, self.wrist_body_ids, out=self.wrist_com_vel)
        torch.index_select(d.body_ang_vel_w, 1, self.wrist_body_ids, out=self.wrist_ang_vel)

"""
센서·로봇 상태 읽기: 스틱 끝 위치·속도, 접촉 지점 (스틱 끝에서 거리), 드럼 접촉력, 자기 충돌
"""

from __future__ import annotations

import torch                                                    # pyright: ignore[reportMissingImports]

from isaaclab.assets import Articulation                        # pyright: ignore[reportMissingImports]
from isaaclab.sensors import ContactSensor                      # pyright: ignore[reportMissingImports]
from isaaclab.utils import math as math_utils                   # pyright: ignore[reportMissingImports]


class StickSensing:
    def __init__(self, robot: Articulation, contact_L: ContactSensor, contact_R: ContactSensor,
                 self_contacts: list, self_kind: torch.Tensor,
                 wrist_body_ids: list[int], tip_offset_left, tip_offset_right, env_origins: torch.Tensor, device):
        self.robot = robot
        self.env_origins = env_origins                                          # (N, 3) env 원점 (월드)
        self.contact_L, self.contact_R = contact_L, contact_R
        self.self_contacts, self.self_kind = self_contacts, self_kind
        self.wrist_body_ids = torch.tensor(wrist_body_ids, device=device)       # [왼 손목, 오른 손목] 링크 번호 # GPU 인덱스 (list 로 인덱싱하면 호출마다 CPU->GPU 복사 = 동기화)
        self.stick_tip_off = torch.tensor([tip_offset_left, tip_offset_right], device=device)    # (2, 3) 손목 링크 -> 스틱 끝
        self.stick_tip_x = torch.tensor([tip_offset_left[0], tip_offset_right[0]], device=device).view(1, 2, 1)   # 손목 링크 x축(스틱 축) 위 스틱 끝 [m]
        # (N, 2, 3) 손목 질량중심 -> 스틱 끝 (링크 좌표). 질량중심은 링크 좌표에서 고정 (질량 랜덤화 없음) 이라 만들 때 한 번 읽음
        self.tip_from_com = self.stick_tip_off - robot.data.body_com_pos_b[:, self.wrist_body_ids]

    # 지금 로봇 상태로 바로 계산 (물리 스텝마다 기록, 테스트) / *_of: SimInputs 버퍼로 계산 (보상·관측, CUDA Graph 안)
    def tip_position(self) -> torch.Tensor:
        d = self.robot.data
        return self.tip_position_of(d.body_pos_w[:, self.wrist_body_ids], d.body_quat_w[:, self.wrist_body_ids])

    def tip_velocity(self) -> torch.Tensor:
        d = self.robot.data
        ids = self.wrist_body_ids
        return self.tip_velocity_of(d.body_quat_w[:, ids], d.body_com_lin_vel_w[:, ids], d.body_ang_vel_w[:, ids])

    def tip_position_of(self, wrist_pos: torch.Tensor, wrist_quat: torch.Tensor) -> torch.Tensor:
        # 스틱 끝 위치 (N, 2, 3) [왼손, 오른손], env 좌표 = 손목 링크 위치 + 회전 x (링크 -> 스틱 끝)
        # wrist_pos: (N, 2, 3) 손목 링크 원점 (월드), wrist_quat: (N, 2, 4)
        off = self.stick_tip_off.unsqueeze(0).expand(wrist_pos.shape[0], -1, -1)     # (N, 2, 3)
        return wrist_pos + math_utils.quat_apply(wrist_quat, off) - self.env_origins[:, None]

    def tip_velocity_of(self, wrist_quat: torch.Tensor, com_vel: torch.Tensor, ang_vel: torch.Tensor) -> torch.Tensor:
        # 스틱 끝 속도 (N, 2, 3) = 손목 질량중심 속도 + 각속도 × (질량중심 -> 팁)  (플래너 입력, planner_test와 같은 값)
        #   = 링크 원점 속도 + 각속도 × (링크 원점 -> 팁). 링크 원점 속도(body_link_lin_vel_w)를 쓰지 않는 이유:
        #   Isaac Lab 이 그 값을 낼 때마다 PhysX 에서 질량중심 위치를 CPU 로 읽어 GPU 로 복사함 (get_coms, env 수에 비례,
        #   물리 스텝마다) -> 메인 스레드 병목. 질량중심은 링크 좌표에서 고정(질량 랜덤화 없음)이라 한 번만 읽음
        # com_vel: (N, 2, 3) 손목 질량중심 속도 (PhysX 값 그대로), ang_vel: (N, 2, 3) 각속도 (월드)
        r = math_utils.quat_apply(wrist_quat, self.tip_from_com)
        return com_vel + torch.cross(ang_vel, r, dim=-1)

    def contact_from_tip(self) -> torch.Tensor:
        # 마지막 물리 스텝의 실제 접촉 지점이 스틱 끝에서 떨어진 거리 (N, 2, M) [m], 접촉 없으면 NaN
        # 접촉 지점을 그 순간의 손목 링크 좌표로 바꾸면 x = 스틱 축 위치 -> 스틱 끝(tip_offset x)까지 거리
        cp = torch.stack([self.contact_L.data.contact_pos_w[:, 0], self.contact_R.data.contact_pos_w[:, 0]], dim=1)   # (N, 2, M, 3) 월드
        pos = self.robot.data.body_pos_w[:, self.wrist_body_ids]                 # (N, 2, 3)
        quat = self.robot.data.body_quat_w[:, self.wrist_body_ids]               # (N, 2, 4)
        M = cp.shape[2]
        local = math_utils.quat_apply_inverse(quat[:, :, None].expand(-1, -1, M, -1), cp - pos[:, :, None])   # (N, 2, M, 3)
        return self.stick_tip_x - local[..., 0]

    def drum_contact_force(self) -> torch.Tensor:
        # 스틱이 드럼에서 받은 힘 벡터 (N, D, 2, M, 3) [N], 2 = [왼손, 오른손]
        # D = 정책 스텝 안의 물리 스텝 수 (센서 history_length), 시간 순 (0이 가장 이른 물리 스텝)
        # contact_offset 안에 들어와도 실제로 닿기 전에는 힘이 0이므로 힘으로 판정
        # 윗면을 위에서 치면 z가 + (드럼이 스틱을 위로 밀어냄), 밑면이면 -
        fL = self.contact_L.data.force_matrix_w_history[:, :, 0]   # (N, D, M, 3), 0이 가장 최근
        fR = self.contact_R.data.force_matrix_w_history[:, :, 0]
        return torch.stack([fL, fR], dim=2).flip(1)

    def self_contact(self) -> torch.Tensor:
        # 자기 충돌 (N, 3) [왼팔–오른팔, 팔–몸통, 같은 팔]: 이번 정책 스텝의 물리 스텝 중 한 번이라도 닿으면 True
        pair = torch.stack(
            [(s.data.force_matrix_w_history.norm(dim=-1) > 1e-3).any(dim=1)[:, 0] for s in self.self_contacts], dim=1
        )   # (N, 8, 11) 팔 부위 8개 x 상대 부위 11개
        return torch.stack([(pair & (self.self_kind == k)).flatten(1).any(dim=1) for k in range(3)], dim=1)

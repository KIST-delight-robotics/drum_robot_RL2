"""
물리 스텝별 기록: 정책 스텝 하나(물리 스텝 D개) 동안 쌓아서 정책 스텝 끝에 StickHitDetector 로 넘김
각 칸 = 그 물리 스텝 직전 상태 (로봇 상태 = 직전 물리 스텝 끝)
"""

from __future__ import annotations

import torch                                                    # pyright: ignore[reportMissingImports]


class SubstepRecord:
    def __init__(self, num_envs: int, num_substeps: int, device):
        N, D = num_envs, num_substeps
        self.tip_vz_pre = torch.zeros((N, D, 2), device=device)      # 물리 스텝 직전 스틱 끝 수직 속도 [m/s] (내려치는 속도)
        self.tip_xy_pre = torch.zeros((N, D, 2, 2), device=device)   # 물리 스텝 직전 스틱 끝 xy [m] (env 좌표) [왼손, 오른손]
        self.wrist_vel_pre = torch.zeros((N, D, 2), device=device)   # 물리 스텝 직전 손목 각속도 [rad/s] [왼손, 오른손], 내려치는 방향 +
        self.wrist_pos_pre = torch.zeros((N, D, 2), device=device)   # 물리 스텝 직전 손목 각도 [rad] [왼손, 오른손], 로봇 좌표계 드는 쪽 + (내려친 폭용)

    def record(self, i: int, tip_vz: torch.Tensor, tip_xy: torch.Tensor, wrist_vel: torch.Tensor, wrist_pos: torch.Tensor):
        # 물리 스텝 i 직전 상태 (칸마다 덮어씀)
        self.tip_vz_pre[:, i] = tip_vz
        self.tip_xy_pre[:, i] = tip_xy
        self.wrist_vel_pre[:, i] = wrist_vel
        self.wrist_pos_pre[:, i] = wrist_pos

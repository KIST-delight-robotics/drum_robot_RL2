"""
물리 스텝별 기록: 정책 스텝 하나(물리 스텝 D개) 동안 쌓아서 정책 스텝 끝에 HitDetector 로 넘김
센서는 마지막 물리 스텝의 접촉 지점만 주므로, 다음 물리 스텝 시작 때 직전 것을 받아 둠
"""

from __future__ import annotations

import torch                                                    # pyright: ignore[reportMissingImports]


class SubstepRecord:
    def __init__(self, num_envs: int, num_substeps: int, num_drums: int, device):
        N, D, M = num_envs, num_substeps, num_drums
        self.contact_from_tip = torch.full((N, D, 2, M), float("nan"), device=device)   # 물리 스텝별 접촉 지점 - 스틱 끝 거리 [m] (접촉 없으면 NaN)
        self.tip_vz_pre = torch.zeros((N, D, 2), device=device)      # 물리 스텝 직전 스틱 끝 수직 속도 [m/s] (내려치는 속도)
        self.wrist_vel_pre = torch.zeros((N, D, 2), device=device)   # 물리 스텝 직전 손목 각속도 [rad/s] [왼손, 오른손], 내려치는 방향 +
        self.wrist_pos_pre = torch.zeros((N, D, 2), device=device)   # 물리 스텝 직전 손목 각도 [rad] [왼손, 오른손], 로봇 좌표계 드는 쪽 + (내려친 폭용)

    def begin(self):
        # 정책 스텝 시작: 접촉 지점 기록 비움 (다른 기록은 칸마다 덮어씀)
        self.contact_from_tip.fill_(float("nan"))

    def record(self, i: int, tip_vz: torch.Tensor, wrist_vel: torch.Tensor, wrist_pos: torch.Tensor,
               prev_contact_from_tip: torch.Tensor | None):
        # 물리 스텝 i 직전 상태 (로봇 상태 = 직전 물리 스텝 끝). prev_contact_from_tip = 물리 스텝 i-1 의 접촉 지점 (i >= 1)
        if prev_contact_from_tip is not None:
            self.contact_from_tip[:, i - 1] = prev_contact_from_tip
        self.tip_vz_pre[:, i] = tip_vz
        self.wrist_vel_pre[:, i] = wrist_vel
        self.wrist_pos_pre[:, i] = wrist_pos

    def finish(self, last_contact_from_tip: torch.Tensor):
        # 정책 스텝 끝: 마지막 물리 스텝 접촉 지점
        self.contact_from_tip[:, -1] = last_contact_from_tip

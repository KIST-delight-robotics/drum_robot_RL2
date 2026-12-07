"""
역기구학
"""

from __future__ import annotations
                # 실제 패키지 누락이 아니라 Isaac Sim이 런타임에서 import path를 추가하는 구조 때문
import torch    # pyright: ignore[reportMissingImports]

from ..specs import PartLength, RobotSpec

class IKSolver:
    def __init__(self, device: torch.device | str):

        self.device = torch.device(device)

        spec = RobotSpec()
        ik_to_name = {i: n for n, i in spec.joint_name_to_ik_result_idx.items()}
        self.limit = [spec.joint_limit[ik_to_name[i]] for i in range(9)]   # IK 결과 순서 관절 제한 (로봇 관절각) [rad]
        part_length = PartLength()
        self.upper_arm = torch.tensor(part_length.upper_arm, device=self.device, dtype=torch.float32)
        self.lower_arm = torch.tensor(part_length.lower_arm, device=self.device, dtype=torch.float32)
        self.stick = torch.tensor(part_length.stick, device=self.device, dtype=torch.float32)
        self.waist = torch.tensor(part_length.waist, device=self.device, dtype=torch.float32)

    def _mark_out_of_limit(self, err: torch.Tensor, theta: torch.Tensor, i: int) -> torch.Tensor:
        # IK 결과 i 번째 관절각이 관절 제한 밖이면 err = 1
        low, high = self.limit[i]
        return torch.where((theta < low) | (theta > high), torch.ones_like(err), err)

    def _get_length(self, theta: torch.Tensor) -> torch.Tensor:

        x = self.lower_arm + self.stick * torch.cos(theta)
        y = self.stick * torch.sin(theta)

        return torch.sqrt(x * x + y * y)

    def _get_theta(self, theta: torch.Tensor) -> torch.Tensor:

        x = self.lower_arm + self.stick * torch.cos(theta)
        y = self.stick * torch.sin(theta)

        return torch.atan2(y, x)

    @torch.no_grad()
    def solve_geometric_ik(
            self,
            pR: torch.Tensor,       # (N, 3)
            pL: torch.Tensor,       # (N, 3)
            theta0: torch.Tensor,   # (N, )
            theta7: torch.Tensor,   # (N, )
            theta8: torch.Tensor,   # (N, )
    ) -> tuple[torch.Tensor, torch.Tensor]:

        err = torch.zeros_like(theta0)

        XR, YR, ZR = pR[:, 0], pR[:, 1], pR[:, 2]
        XL, YL, ZL = pL[:, 0], pL[:, 1], pL[:, 2]

        # constants
        L1 = self.upper_arm
        S  = self.waist

        L2_R = self._get_length(theta7)
        L2_L = self._get_length(theta8)

        # shoulder positions
        shoulderXR = 0.5 * S * torch.cos(theta0)
        shoulderYR = 0.5 * S * torch.sin(theta0)
        shoulderXL = -0.5 * S * torch.cos(theta0)
        shoulderYL = -0.5 * S * torch.sin(theta0)

        # ---- q1 ----
        theta01 = torch.atan2(YR - shoulderYR, XR - shoulderXR)
        theta1 = theta01 - theta0

        err = self._mark_out_of_limit(err, theta1, 1)

        # ---- q2 ----
        theta02 = torch.atan2(YL - shoulderYL, XL - shoulderXL)
        theta2 = theta02 - theta0

        err = self._mark_out_of_limit(err, theta2, 2)

        # =========================
        # Right arm geometry
        # =========================
        zeta_r = - 1 * ZR
        r2_r = (YR - shoulderYR) ** 2 + (XR - shoulderXR) ** 2

        x_r = zeta_r * zeta_r + r2_r - L1 * L1 - L2_R * L2_R
        rad_r = 4.0 * L1 * L1 * L2_R * L2_R - x_r * x_r

        sqrt_bad_r = rad_r < 0.0
        err = torch.where(sqrt_bad_r, torch.ones_like(err), err)

        # 안전 sqrt
        y_r = torch.sqrt(torch.clamp(rad_r, min=0.0))

        theta4 = torch.atan2(y_r, x_r)
        theta34 = torch.atan2(torch.sqrt(torch.clamp(r2_r, min=0.0)), zeta_r)
        theta3 = theta34 - torch.atan2(L2_R * torch.sin(theta4), L1 + L2_R * torch.cos(theta4))

        err = self._mark_out_of_limit(err, theta3, 3)

        # =========================
        # Left arm geometry
        # =========================
        zeta_l = -1 * ZL
        r2_l = (YL - shoulderYL) ** 2 + (XL - shoulderXL) ** 2

        x_l = zeta_l * zeta_l + r2_l - L1 * L1 - L2_L * L2_L
        rad_l = 4.0 * L1 * L1 * L2_L * L2_L - x_l * x_l

        sqrt_bad_l = rad_l < 0.0
        err = torch.where(sqrt_bad_l, torch.ones_like(err), err)

        y_l = torch.sqrt(torch.clamp(rad_l, min=0.0))

        theta6 = torch.atan2(y_l, x_l)
        theta56 = torch.atan2(torch.sqrt(torch.clamp(r2_l, min=0.0)), zeta_l)
        theta5 = theta56 - torch.atan2(L2_L * torch.sin(theta6), L1 + L2_L * torch.cos(theta6))

        err = self._mark_out_of_limit(err, theta5, 5)

        # adjust theta4/theta6 by stick geometry
        theta4 = theta4 - self._get_theta(theta7)
        theta6 = theta6 - self._get_theta(theta8)

        err = self._mark_out_of_limit(err, theta4, 4)

        err = self._mark_out_of_limit(err, theta6, 6)

        out = torch.stack(
            [theta0, theta1, theta2, theta3, theta4, theta5, theta6, theta7, theta8],
            dim=-1
        )  # (N,9)

        # nan 체크
        nan_bad = torch.isnan(out[:, :9]).any(dim=-1)
        err[nan_bad] = 1.0

        # (우측/좌측 중 하나라도 sqrt_bad면 해당 row를 에러상태로 강제)
        sqrt_bad = sqrt_bad_r | sqrt_bad_l
        if sqrt_bad.any():
            out[sqrt_bad, :] = 0.0
            err[sqrt_bad] = 1.0

        return out, err
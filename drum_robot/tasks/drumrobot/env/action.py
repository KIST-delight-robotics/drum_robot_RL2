"""
행동 -> 누적 관절 목표 (정책 인터페이스)

실기 호스트도 이 식과 똑같이 계산해야 함 -> 바꾸면 scripts/deploy/export_policy.py 를 같이 확인
(지연·양자화는 motor.py, 외란·드럼 랜덤화는 randomization.py: 실기에서는 저절로 일어나는 일이라 배포 코드와 무관)
"""

from __future__ import annotations

import torch                                                    # pyright: ignore[reportMissingImports]

from isaaclab.utils import configclass                          # pyright: ignore[reportMissingImports]


@configclass
class ActionCfg:
    # 목표 = 직전 목표 + a x scale x step_dt (직전 목표에 누적)
    scale: float = 13.0                 # 팔·허리 목표 이동 속도 상한 [rad/s]
    wrist_scale: float = 20.0           # 손목 목표 이동 속도 상한 [rad/s]


class JointTargetAction:
    # 정책 출력 (N, 9) = 관절별 목표 속도 -> 누적 목표 target_q. 제어 관절 순서, 로봇 좌표계
    def __init__(self, cfg: ActionCfg, ctrl_joint_names: list[str], num_envs: int, max_lead: torch.Tensor,
                 low: torch.Tensor, high: torch.Tensor, step_dt: float, device):
        n = len(ctrl_joint_names)
        self.scale = torch.tensor([cfg.wrist_scale if "wrist" in name else cfg.scale for name in ctrl_joint_names],
                                  device=device, dtype=torch.float32).unsqueeze(0)   # (1, 9) 행동 1 = 이 속도 [rad/s]
        # 목표가 측정값보다 앞설 수 있는 최대 폭 = 토크 제한 / 강성 [rad] (더 앞서도 토크는 안 늘고 되돌리는 시간만 늘어남)
        self.max_lead = max_lead                                                     # (1, 9)
        self.low, self.high = low, high                                              # 관절 제한
        self.dt = step_dt
        self.frozen_ids: list[int] = []                                              # 행동 0으로 고정할 관절 (없음: 9개 모두 학습)
        self.target_q = torch.zeros((num_envs, n), device=device)                   # 누적 목표
        self.actions = torch.zeros((num_envs, n), device=device)                    # 직전 행동 (관측용, 첫 관측이 행동보다 먼저라 미리 만듦)

    def process(self, actions: torch.Tensor, robot_q: torch.Tensor) -> torch.Tensor:
        # actions: (N, 9) 정책 출력, robot_q: (N, 9) 실기 피드백과 같은 측정 각도 (max_lead 기준)
        # 갱신: self.actions = 적용한 행동 (clamp ±1, 고정 관절 0), self.target_q = 새 누적 목표
        actions = torch.clamp(actions.to(torch.float32), -1.0, 1.0)
        if self.frozen_ids:                                                                  # 고정 관절 = 목표 유지 (기본 없음: list 검사라 동기화 없음)
            actions[:, self.frozen_ids] = 0.0
        target_q = self.target_q + actions * self.scale * self.dt                            # 직전 목표 + 행동 (행동 0이면 목표 유지 -> 중력을 버팀)
        target_q = torch.max(torch.min(target_q, robot_q + self.max_lead), robot_q - self.max_lead)   # 측정값 ± 최대 앞섬
        target_q = torch.max(torch.min(target_q, self.high), self.low)                      # 관절 제한
        self.actions.copy_(actions)                                                          # 버퍼 주소 유지 (CUDA Graph 대비)
        self.target_q.copy_(target_q)
        return target_q

    def reset(self, env_ids: torch.Tensor, init_q: torch.Tensor):
        self.target_q[env_ids] = torch.max(torch.min(init_q, self.high), self.low)   # 누적 목표 = 시작 자세 (관절 제한 안)
        self.actions[env_ids] = 0.0                                                  # 새 에피소드 첫 관측에 이전 에피소드 행동이 안 들어가게

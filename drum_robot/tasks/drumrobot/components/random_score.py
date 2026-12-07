"""
무작위 악보: 에피소드마다 템포를 고르고, 16분음표 격자 위에 간격(칸 수)을 무작위로 이어 붙임
값 = 1 (세기 없음)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch    # pyright: ignore[reportMissingImports]


@dataclass
class RandomScoreCfg:
    bpm_range: tuple = (70.0, 130.0)           # 에피소드마다 템포 [BPM]
    gap_units: tuple = (1, 2, 3, 4)            # 다음 음표까지 간격 [16분음표 칸]
    gap_probs: tuple = (0.4, 0.3, 0.15, 0.15)  # 각 간격이 나올 확률
    repeat_prob: float = 0.3                   # 직전과 같은 드럼을 다시 칠 확률 (전체 분포는 8개 균등 유지)


class RandomScoreGenerator:
    def __init__(self, cfg: RandomScoreCfg, num_drums: int, episode_length_step: int, step_dt: float,
                 hit_window_step: int, start_offset_steps: int, device):
        self.cfg = cfg
        self.device = torch.device(device)
        self.num_drums = num_drums
        self.T = episode_length_step
        self.step_dt = step_dt
        self.hit_window_step = hit_window_step         # 에피소드 끝 이만큼은 판정 안 해서 비움
        self.start_offset_steps = start_offset_steps   # 첫 음표 앞 빈 스텝

    def sample(self, n: int) -> torch.Tensor:
        # 악보 n 개 -> (n, T, M)
        #   가장 짧은 간격 = 최고 템포의 16분음표 1칸 (130 BPM -> 115 ms)
        #   드럼: 직전 드럼 반복(repeat_prob) 또는 나머지 7개 중 균등 -> 전체 분포는 8개 균등
        cfg = self.cfg
        N, T, M = n, self.T, self.num_drums
        dt, dev = self.step_dt, self.device
        s = self.start_offset_steps
        e = T - self.hit_window_step                                            # 끝 매칭 범위만큼은 비움

        # 1) 템포 -> 16분음표 한 칸 길이 [s]
        lo, hi = cfg.bpm_range
        unit_s = 60.0 / (lo + (hi - lo) * torch.rand(N, device=dev)) / 4           # (N,)

        # 2) 간격: 칸 수를 확률표에서 뽑아 이어 붙임
        K = int((e - s) * dt / (60.0 / hi / 4)) + 1                                 # 가장 촘촘할 때 들어가는 음표 수
        units = torch.tensor(cfg.gap_units, device=dev, dtype=torch.float32)
        probs = torch.tensor(cfg.gap_probs, device=dev)
        g = units[torch.multinomial(probs, N * K, replacement=True).view(N, K)]     # (N, K) 칸 수
        cum = torch.cumsum(g, dim=1) - g[:, :1] * torch.rand(N, 1, device=dev)      # 첫 음 시각도 에피소드마다 다르게
        t = s + torch.round(cum * unit_s[:, None] / dt).long()                      # (N, K) 음표 스텝
        valid = t < e

        # 3) 드럼
        drum = torch.empty((N, K), dtype=torch.long, device=dev)
        drum[:, 0] = torch.randint(0, M, (N,), device=dev)
        for k in range(1, K):
            other = (drum[:, k - 1] + torch.randint(1, M, (N,), device=dev)) % M   # 직전과 다른 7개 중 균등
            repeat = torch.rand(N, device=dev) < cfg.repeat_prob
            drum[:, k] = torch.where(repeat, drum[:, k - 1], other)

        rds_rand = torch.zeros((N, T, M), device=dev, dtype=torch.int64)
        n_idx = torch.arange(N, device=dev)[:, None].expand(N, K)
        rds_rand[n_idx[valid], t[valid], drum[valid]] = 1
        return rds_rand

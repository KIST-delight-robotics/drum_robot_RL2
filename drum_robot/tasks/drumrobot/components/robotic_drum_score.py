"""
목표 악보 (RDS: robotic drum score): env 별 에피소드 악보 (N, T, M) 와 다음 음표 조회
리셋 때 악보를 MIDI 마디 (midi_score_bank.py) 와 무작위 악보 (random_score.py) 에서 score_ratio 비율로 채움
값 = 음표 세기 1~7 (무작위 악보는 1), 0 = 없음
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch    # pyright: ignore[reportMissingImports]

from .midi_score_bank import MidiScoreBank, MidiScoreCfg
from .random_score import RandomScoreGenerator, RandomScoreCfg


@dataclass
class RDSCfg:
    # 타격 관측
    max_lookahead_s: float = 1.0    # 최대 관측 범위 (초)
    num_hits: int = 6               # 최대 관측 타격 개수

    start_offset_steps: int = 20    # 첫 음표 앞 빈 스텝 (MIDI·무작위 공통)
    score_ratio: float = 1.0        # 리셋 때 MIDI 마디 악보 비율 (나머지는 무작위 악보). 1.0 = MIDI 만 (음표별 세기 1~7 이 있음)
    midi: MidiScoreCfg = field(default_factory=MidiScoreCfg)
    random: RandomScoreCfg = field(default_factory=RandomScoreCfg)


class RDS:
    def __init__(self, cfg: RDSCfg, num_envs: int, num_drums: int, episode_length_step: int, max_lookahead_step: int,
                 step_dt: float, hit_window_step: int, device):
        self.device = torch.device(device)
        self.cfg = cfg
        self.max_lookahead_step = max_lookahead_step
        args = (num_drums, episode_length_step, step_dt, hit_window_step, cfg.start_offset_steps, device)
        self.midi = MidiScoreBank(cfg.midi, *args)
        self.random = RandomScoreGenerator(cfg.random, *args)
        self.fixed_score: torch.Tensor | None = None                     # (T, M) 정해진 곡 (tests/deploy 재생용, None = 학습처럼 뽑음)
        self.rds = torch.zeros((num_envs, episode_length_step, num_drums), device=self.device, dtype=torch.int64)

    def get_next_hits(self, step: torch.Tensor) -> torch.Tensor:
        """
        현재 step 이후 max_lookahead_step 안에 있는 다음 K개 타격 이벤트를 반환.

        Args:
            step: (N,)       # 현재 step

        Returns:
            next_hits_obs: (N, K, M + 2)
                [:, :, :M]     = target drum multi-hot
                [:, :, M]      = normalized time_to_hit, 0.0 ~ 1.0
                [:, :, M + 1]  = valid flag, 1이면 유효 이벤트, 0이면 없음
        """
        N, T, M = self.rds.shape
        L = self.max_lookahead_step
        K = self.cfg.num_hits

        # 현재 step부터 L step 이후까지의 index 생성
        offsets = torch.arange(L, device=self.device, dtype=torch.long)  # (L,) # offset=0을 포함
        idx = step.unsqueeze(1) + offsets.unsqueeze(0)              # (N, L)

        valid_time = (idx >= 0) & (idx < T)                         # (N, L)
        idx_clamped = idx.clamp(0, T - 1)

        # 미래 RDS window 추출
        future_rds = self.rds.gather(
            dim=1,
            index=idx_clamped.unsqueeze(-1).expand(-1, -1, M)
        )   # (N, L, M)

        # T 범위 밖은 0 처리
        future_rds = future_rds * valid_time.unsqueeze(-1).to(future_rds.dtype)

        # 해당 timestep에 하나 이상의 드럼 hit가 있으면 event
        event_mask = future_rds.sum(dim=-1) > 0  # (N, L)

        # 각 env별 event 순서 번호
        # event가 아닌 위치도 값은 생기지만 event_mask로 다시 걸러냄
        event_order = torch.cumsum(event_mask.to(torch.long), dim=1) - 1    # (N, L)  # torch.cumsum: dim 방향으로 누적 합

        # K개까지만 선택
        selected = event_mask & (event_order >= 0) & (event_order < K)  # (N, L)

        # 출력 버퍼 생성
        next_targets = torch.zeros((N, K, M), device=self.device, dtype=torch.float32)
        next_times = torch.ones((N, K, 1), device=self.device, dtype=torch.float32)
        next_valid = torch.zeros((N, K, 1), device=self.device, dtype=torch.float32)

        if selected.any():
            env_idx, time_idx = torch.where(selected)      # 선택된 event 위치  # (num_selected,)
            hit_idx = event_order[env_idx, time_idx]       # 몇 번째 hit인지, 0 ~ K-1

            # target multi-hot
            next_targets[env_idx, hit_idx] = future_rds[env_idx, time_idx].to(torch.float32)

            # normalized time_to_hit
            # offset 0이면 지금, offset L이면 horizon 끝
            time_norm = offsets[time_idx].to(torch.float32) / float(L - 1)
            time_norm = torch.clamp(time_norm, 0.0, 1.0)

            next_times[env_idx, hit_idx, 0] = time_norm
            next_valid[env_idx, hit_idx, 0] = 1.0

        next_hits = torch.cat(
            [next_targets, next_times, next_valid],
            dim=-1
        )   # (N, K, M+2)

        return next_hits

    def get_rds(self) -> torch.Tensor:
        return self.rds

    def set_fixed_score(self, score: torch.Tensor | None):
        # 리셋 때 뽑지 않고 이 곡 (T, M) 을 모든 env 에 씀 (None 이면 다시 뽑음)
        self.fixed_score = score

    def reset(self, env_ids: torch.Tensor):
        N = len(env_ids)
        if self.fixed_score is not None:
            self.rds[env_ids] = self.fixed_score[None].expand(N, -1, -1)
            return

        num_score = int(N * self.cfg.score_ratio)
        torch.randperm(N, device=self.device)           # 결과에 안 쓰임 (예전에 env 를 나누던 순열). 지우면 이후 난수가 달라져 남김

        outputs = []
        if num_score > 0:
            outputs.append(self.midi.sample(num_score))
        if N - num_score > 0:
            outputs.append(self.random.sample(N - num_score))
        self.rds[env_ids] = torch.cat(outputs, dim=0)

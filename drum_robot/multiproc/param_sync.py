"""
학습 rank 의 파라미터·정규화 통계를 수집 rank 로 복사: 모듈 state_dict 항목마다 공유 텐서 하나 (CUDA IPC)
publish (학습 rank): 내 값 -> 공유 텐서
load (수집 rank):    공유 텐서 -> 내 값 (제자리 복사)
순서 (이벤트·barrier) 는 부르는 쪽 (SharedPPO.sync_params) 이 맞춤

RunningStandardScaler 는 학습 중 버퍼를 새 텐서로 바꿔 끼움 -> state_dict 를 매번 다시 읽음
"""

from __future__ import annotations

from typing import Iterator

import torch

from .control_channel import ControlChannel
from .shared_tensors import SharedTensors


class ParamSync:
    def __init__(self, channel: ControlChannel, modules: dict[str, torch.nn.Module], device: torch.device):
        self.modules = modules
        specs = {f"{m}.{k}": (tuple(t.shape), t.dtype) for m, mod in modules.items() for k, t in mod.state_dict().items()}
        self.shared = SharedTensors(channel, specs, device)

    def _pairs(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        # (공유 텐서, 내 텐서)
        for m, mod in self.modules.items():
            for k, t in mod.state_dict().items():
                yield self.shared[f"{m}.{k}"], t

    @torch.no_grad()
    def publish(self):
        for s, t in self._pairs():
            s.copy_(t)

    @torch.no_grad()
    def load(self):
        for s, t in self._pairs():
            t.copy_(s)

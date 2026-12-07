"""
CUDA IPC 공유 텐서: owner rank 가 GPU 에 할당 -> IPC 핸들 (작은 바이트열) 만 제어 채널로 보냄 -> 다른 rank 가 같은 메모리를 엶
모든 rank 의 self.tensors[name] 이 같은 GPU 메모리 (복사 없음). 읽고 쓰는 순서는 ProcessEvents 로 맞춤
"""

from __future__ import annotations

import torch
from torch.multiprocessing.reductions import reduce_tensor

from .control_channel import ControlChannel


class SharedTensors:
    def __init__(self, channel: ControlChannel, specs: dict[str, tuple[tuple[int, ...], torch.dtype]], device: torch.device,
                 owner: int = 0, fill: float = 0.0):
        # specs: 이름 -> (shape, dtype). 모든 rank 가 같은 specs 로 부름 (모양 확인용)
        if channel.rank == owner:
            self.tensors = {k: torch.full(shape, fill, dtype=dtype, device=device) for k, (shape, dtype) in specs.items()}
            handles = {k: reduce_tensor(t) for k, t in self.tensors.items()}
        else:
            handles = None
        handles = channel.broadcast(handles, src=owner)
        if channel.rank != owner:
            self.tensors = {k: fn(*args) for k, (fn, args) in handles.items()}
            for k, (shape, dtype) in specs.items():
                t = self.tensors[k]
                if tuple(t.shape) != tuple(shape) or t.dtype != dtype or t.device != device:
                    raise RuntimeError(f"공유 텐서 {k} 불일치: {tuple(t.shape)} {t.dtype} {t.device} (기대 {shape} {dtype} {device})")

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.tensors[name]

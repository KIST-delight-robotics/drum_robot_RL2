"""
skrl 메모리의 공유 버전: 버퍼 [T, K·N, ...] 를 CUDA IPC 로 모든 rank 가 공유
- 쓰기 (add_samples): 자기 rank 구간 [:, rank·N : (rank+1)·N] 에만
- 읽기 (get_tensor_by_name, sample_all): 전체 K·N env
env 순서가 rank 순서라서 펼친 (스텝, env) 배치가 단일 프로세스 K·N env 메모리와 같음
-> skrl PPO 의 GAE·bootstrap·advantage·미니배치 계산을 그대로 씀 (미니배치 = 펼친 메모리를 순서대로 자름, 섞지 않음)

텐서 만들기 (create_tensor) 는 모든 rank 가 같은 순서로 부름 (agent 만들 때, 제어 채널 집합 연산)
skrl 기본과 같이 float 텐서는 NaN 으로 채움 (할당한 rank 0 만, 핸들 보내기 전)
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import gymnasium
import torch
from skrl.memories.torch import RandomMemory
from skrl.utils.spaces.torch import compute_space_size

from .control_channel import ControlChannel
from .shared_tensors import SharedTensors


class SharedMemory(RandomMemory):
    def __init__(self, memory_size: int, channel: ControlChannel, envs_per_proc: int, device: torch.device, **kwargs):
        super().__init__(memory_size=memory_size, num_envs=channel.world_size * envs_per_proc, device=device, **kwargs)
        self.channel = channel
        self.envs_per_proc = envs_per_proc
        self.rank_slice = slice(channel.rank * envs_per_proc, (channel.rank + 1) * envs_per_proc)

    def create_tensor(self, name: str, size: Union[int, Tuple[int], gymnasium.Space], dtype: Optional[torch.dtype] = None,
                      keep_dimensions: bool = False) -> bool:
        if not keep_dimensions:
            size = compute_space_size(size, occupied_size=True)
        if name in self.tensors:
            tensor = self.tensors[name]
            if tensor.size(-1) != size:
                raise ValueError(f"Size of tensor {name} ({size}) doesn't match the existing one ({tensor.size(-1)})")
            if dtype is not None and tensor.dtype != dtype:
                raise ValueError(f"Dtype of tensor {name} ({dtype}) doesn't match the existing one ({tensor.dtype})")
            return False
        shape = (self.memory_size, self.num_envs, *size) if keep_dimensions else (self.memory_size, self.num_envs, size)
        view_shape = (-1, *size) if keep_dimensions else (-1, size)
        dtype = dtype or torch.get_default_dtype()
        fill = float("nan") if dtype.is_floating_point else 0
        tensor = SharedTensors(self.channel, {name: (shape, dtype)}, self.device, fill=fill)[name]
        setattr(self, f"_tensor_{name}", tensor)
        self.tensors[name] = tensor
        self.tensors_view[name] = tensor.view(*view_shape)
        self.tensors_keep_dimensions[name] = keep_dimensions
        return True

    def add_samples(self, **tensors: torch.Tensor) -> None:
        # 이번 스텝 자기 rank env N 개 (모양 (N, ...))
        for name, tensor in tensors.items():
            if name in self.tensors:
                if tensor.shape[0] != self.envs_per_proc:
                    raise ValueError(f"{name}: {tensor.shape[0]} envs != envs per process {self.envs_per_proc}")
                self.tensors[name][self.memory_index, self.rank_slice].copy_(tensor)
        self.memory_index += 1
        if self.memory_index >= self.memory_size:
            self.memory_index = 0
            self.filled = True

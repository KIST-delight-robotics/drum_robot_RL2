"""
제어 채널 (CPU): gloo 프로세스 그룹. 시작할 때 핸들 교환, rollout 경계의 barrier 만 씀 (텐서 데이터는 SharedTensors)

rank / world_size 는 인자로만 넘김: RANK, WORLD_SIZE, LOCAL_RANK 환경변수를 쓰지 않음
(skrl 은 이 환경변수가 있으면 자체 분산 학습을 켬 -> 우리 구조와 무관하게 꺼 둬야 함)
"""

from __future__ import annotations

import os
from typing import Any

import torch.distributed as dist

SKRL_DIST_ENV = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE")


class ControlChannel:
    def __init__(self, rank: int, world_size: int, port: int, host: str = "127.0.0.1"):
        leaked = [k for k in SKRL_DIST_ENV if k in os.environ]
        if leaked:
            raise RuntimeError(f"Distributed env vars are set (would enable skrl's own distributed training): {leaked}")
        self.rank = rank
        self.world_size = world_size
        dist.init_process_group("gloo", init_method=f"tcp://{host}:{port}", rank=rank, world_size=world_size)

    def barrier(self):
        dist.barrier()

    def broadcast(self, obj: Any, src: int) -> Any:
        # src 의 obj (pickle 가능한 작은 값) 를 모두에게
        box = [obj if self.rank == src else None]
        dist.broadcast_object_list(box, src=src)
        return box[0]

    def all_gather(self, obj: Any) -> list[Any]:
        # rank 순서대로 모든 rank 의 obj
        out: list[Any] = [None] * self.world_size
        dist.all_gather_object(out, obj)
        return out

    def close(self):
        dist.destroy_process_group()

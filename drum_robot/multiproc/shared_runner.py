"""
skrl Runner 와 같은 설정 (yaml) 으로 모델·agent·trainer 를 만들되 공유 버전으로 바꿔 끼움
  RandomMemory -> SharedMemory, PPO -> SharedPPO, SequentialTrainer -> SharedTrainer
모델·전처리기·학습률 스케줄러·보상 스케일 처리는 skrl Runner 그대로 (같은 seed 면 같은 초기값)
"""

from __future__ import annotations

import functools

from skrl.utils.runner.torch import Runner

from .control_channel import ControlChannel
from .progress import ProgressFile
from .shared_memory import SharedMemory
from .shared_ppo import SharedPPO
from .shared_trainer import SharedTrainer

SUPPORTED = {"agent": "ppo", "memory": "randommemory", "trainer": "sequentialtrainer"}


class SharedRunner(Runner):
    def __init__(self, env, cfg: dict, channel: ControlChannel, progress: ProgressFile):
        # env: skrl 로 감싼 Isaac Lab env (이 rank 의 N 개), progress: 학습 진행 파일 (학습 rank 가 씀)
        for part, name in SUPPORTED.items():
            if cfg[part]["class"].lower() != name:
                raise ValueError(f"Multi-process training supports only {part}.class = {name}, got {cfg[part]['class']}")
        self.channel = channel
        self.progress = progress
        self.env_check = env.unwrapped.check_nan
        self.info_key = cfg["trainer"]["environment_info"]
        super().__init__(env, cfg)

    def _component(self, name: str):
        n = name.lower()
        if n == "randommemory":
            return self._memory
        if n == "ppo":
            return functools.partial(SharedPPO, channel=self.channel, env_check=self.env_check, info_key=self.info_key)
        if n == "sequentialtrainer":
            return functools.partial(SharedTrainer, progress=self.progress)
        return super()._component(name)

    def _memory(self, num_envs: int, device, memory_size: int) -> SharedMemory:
        # skrl Runner 는 이 rank 의 env 수로 부름 -> 전체 K·N 공유 메모리
        return SharedMemory(memory_size, self.channel, num_envs, device)

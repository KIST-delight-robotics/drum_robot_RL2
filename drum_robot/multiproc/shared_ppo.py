"""
여러 프로세스가 하나의 PPO 를 학습: 모든 rank 가 수집, rank 0 (학습 rank) 만 업데이트

rollout (64 스텝) 동안 (모든 rank)
  같은 파라미터로 행동 -> 자기 env N 개의 전이를 공유 메모리 (SharedMemory) 자기 구간에 기록
  보상 계산·value·time-limit bootstrap 은 skrl PPO.record_transition 과 같음
  통계용 원래 보상과 Info (env 로그 평균) 도 공유 버퍼에 기록 (스텝마다 GPU -> CPU 동기화 없음)
rollout 끝
  모든 rank: 자기 env NaN 확인 -> 다음 상태 기록 -> 내 이벤트 -> barrier
  학습 rank: 모든 rank 이벤트 대기 -> 통계를 스텝별로 다시 계산 (전체 K·N env, skrl 과 같은 순서·같은 함수)
             -> skrl PPO._update 그대로 (전체 K·N env 메모리로 GAE·bootstrap·advantage·미니배치)
             -> 체크포인트·텐서보드 -> 파라미터·정규화 통계 공개
  수집 rank: 학습 rank 이벤트 대기 -> 파라미터·정규화 통계 복사 -> 다음 rollout
             (이 대기 뒤에야 메모리에 다시 씀: 학습 rank 가 다 읽기 전에 덮어쓰지 않음)

로그·체크포인트는 학습 rank 만 (나머지는 write_interval·checkpoint_interval 0 으로 만듦)
학습 rank 는 진행 표시용으로 최근 에피소드 평균 보상 (episode_return) 과 마지막 체크포인트 (last_checkpoint) 를 들고 있음
K=1 이면 계산이 skrl PPO + SequentialTrainer 와 같음 (통계도 같은 값, 같은 스텝 번호)
"""

from __future__ import annotations

import os
from typing import Any, Callable

import numpy as np
import torch
from skrl.agents.torch.base import Agent
from skrl.agents.torch.ppo import PPO
from skrl.utils.spaces.torch import compute_space_size

from .control_channel import ControlChannel
from .param_sync import ParamSync
from .process_events import ProcessEvents
from .shared_memory import SharedMemory
from .shared_tensors import SharedTensors


class SharedPPO(PPO):
    def __init__(self, channel: ControlChannel, env_check: Callable[[], None], info_key: str, **kwargs):
        # env_check: 자기 env 의 NaN 확인 (있으면 예외), info_key: env infos 에서 텐서보드 "Info / 키" 로 기록할 항목
        super().__init__(**kwargs)
        if not isinstance(self.memory, SharedMemory):
            raise TypeError(f"SharedPPO memory must be SharedMemory, got {type(self.memory)}")
        self.channel = channel
        self.env_check = env_check
        self.info_key = info_key
        self.learner = channel.rank == 0
        self.episode_return: float | None = None    # 최근 끝난 에피소드 평균 보상 (진행 표시)
        self.last_checkpoint: str | None = None     # 마지막으로 저장한 체크포인트 (진행 표시)

    def init(self, trainer_cfg: dict | None = None) -> None:
        # 공유 텐서·이벤트 만들기는 모든 rank 가 같은 순서로 (제어 채널 집합 연산)
        super().init(trainer_cfg=trainer_cfg)
        T, KN = self.memory.memory_size, self.memory.num_envs
        shared = SharedTensors(self.channel, {
            "raw_rewards": ((T, KN, 1), torch.float32),                                              # 원래 보상 (통계용)
            "next_states": ((KN, compute_space_size(self.observation_space)), torch.float32),       # rollout 마지막 다음 상태 (GAE last value)
        }, self.device)
        self._raw_rewards, self._next_states = shared["raw_rewards"], shared["next_states"]
        self._info: torch.Tensor | None = None          # (T, K, 항목 수): 첫 스텝에서 항목을 보고 만듦
        self._info_names: list[str] = []
        self.events = ProcessEvents(self.channel, self.device)
        modules = {"policy": self.policy, "value": self.value,
                   "state_preprocessor": self._state_preprocessor, "value_preprocessor": self._value_preprocessor}
        self.params = ParamSync(self.channel, {k: m for k, m in modules.items() if isinstance(m, torch.nn.Module)}, self.device)

    def sync_params(self):
        # 학습 rank 파라미터·정규화 통계 -> 모든 rank (시작할 때, 업데이트 뒤)
        if self.learner:
            self.params.publish()
            self.events.signal()
        self.channel.barrier()
        if not self.learner:
            self.events.wait(0)
            self.params.load()

    def _record_info(self, i: int, info: dict[str, Any]):
        # skrl SequentialTrainer 와 같은 항목: 원소 하나인 텐서
        items = {k: v for k, v in info.items() if isinstance(v, torch.Tensor) and v.numel() == 1}
        if self._info is None:
            self._info_names = list(items)
            shape = (self.memory.memory_size, self.channel.world_size, len(items))
            self._info = SharedTensors(self.channel, {"info": (shape, torch.float32)}, self.device)["info"]
        if list(items) != self._info_names:
            raise RuntimeError(f"Info items changed: {list(items)} != {self._info_names}")
        self._info[i, self.channel.rank].copy_(torch.stack([v.reshape(()) for v in items.values()]))

    def record_transition(self, states: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, next_states: torch.Tensor,
                          terminated: torch.Tensor, truncated: torch.Tensor, infos: Any, timestep: int, timesteps: int) -> None:
        # skrl PPO.record_transition 과 같은 계산 (secondary memory 없음)
        # 다른 점: 보상·에피소드 통계 (Agent.record_transition) 는 여기서 안 냄 -> rollout 끝에 학습 rank 가 전체 env 로
        i = self.memory.memory_index
        self._raw_rewards[i, self.memory.rank_slice].copy_(rewards)
        self._record_info(i, infos[self.info_key])

        self._current_next_states = next_states
        if self._rewards_shaper is not None:
            rewards = self._rewards_shaper(rewards, timestep, timesteps)
        with torch.autocast(device_type=self._device_type, enabled=self._mixed_precision):
            values, _, _ = self.value.act({"states": self._state_preprocessor(states)}, role="value")
            values = self._value_preprocessor(values, inverse=True)
        if self._time_limit_bootstrap:
            rewards += self._discount_factor * values * truncated
        self.memory.add_samples(states=states, actions=actions, rewards=rewards, next_states=next_states,
                                terminated=terminated, truncated=truncated, log_prob=self._current_log_prob, values=values)

    def post_interaction(self, timestep: int, timesteps: int) -> None:
        # rollout 중간: 아무것도 안 함 (통계·체크포인트는 rollout 끝에 학습 rank 가 스텝별로)
        # 마지막 rollout 이 덜 찼으면 (timesteps 가 rollouts 의 배수가 아님) 그 스텝들은 업데이트·통계 없음
        self._rollout += 1
        if self._rollout % self._rollouts:
            return
        self.env_check()
        self._next_states[self.memory.rank_slice].copy_(self._current_next_states)
        self.events.signal()
        self.channel.barrier()
        if self.learner:
            self.events.wait_all()
            self._replay_tracking(timestep, timesteps)
            self._current_next_states = self._next_states
            if timestep >= self._learning_starts:
                self.set_mode("train")
                self._update(timestep, timesteps)
                self.set_mode("eval")
            Agent.post_interaction(self, timestep, timesteps)
        self.sync_params()

    def write_checkpoint(self, timestep: int, timesteps: int) -> None:
        # skrl 그대로 저장 + 진행 표시용 설명 (best_agent.pt 를 이번에 새로 썼는지 포함)
        best = bool(self.checkpoint_best_modules["modules"]) and not self.checkpoint_best_modules["saved"]
        super().write_checkpoint(timestep, timesteps)
        self.last_checkpoint = (f"{os.path.join(self.experiment_dir, 'checkpoints')} step {timestep}"
                                + (f", best_agent.pt updated (return {self.checkpoint_best_modules['reward']:.2f})" if best else ""))

    def _replay_tracking(self, timestep: int, timesteps: int):
        # 방금 끝난 rollout 의 스텝 t0..timestep 을 skrl 과 같은 순서로: 보상·에피소드 통계 -> Info -> (마지막 스텝 빼고) 체크포인트·텐서보드
        # 전체 K·N env 기준 (env 순서 = rank 순서, 단일 프로세스 K·N env 와 같은 배치)
        if self.write_interval <= 0 and self.checkpoint_interval <= 0:
            return
        T = self._rollouts
        t0 = timestep - T + 1
        term, trunc = self.memory.get_tensor_by_name("terminated"), self.memory.get_tensor_by_name("truncated")
        info = self._info.mean(dim=1).tolist()                                    # (T, 항목) rank 평균 (rank 당 env 수가 같음)
        for i in range(T):
            Agent.record_transition(self, None, None, self._raw_rewards[i], None, term[i], trunc[i], None, t0 + i, timesteps)
            if len(self._track_rewards):            # 텐서보드 기록 때 비워지므로 그 전에 읽음
                self.episode_return = float(np.mean(self._track_rewards))
            for k, v in zip(self._info_names, info[i]):
                self.track_data(f"Info / {k}", v)
            if i < T - 1:
                Agent.post_interaction(self, t0 + i, timesteps)

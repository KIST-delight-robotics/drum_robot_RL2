"""
skrl SequentialTrainer 의 단일 agent 학습 루프를 SharedPPO 용으로
다른 점: 시작할 때 학습 rank 파라미터를 모든 rank 로 복사, Info 기록은 SharedPPO 가 (rollout 끝에 전체 worker 기준)
"""

from __future__ import annotations

import sys

import torch
import tqdm
from skrl.trainers.torch import SequentialTrainer

from .shared_ppo import SharedPPO


class SharedTrainer(SequentialTrainer):
    def single_agent_train(self) -> None:
        agent: SharedPPO = self.agents
        states, infos = self.env.reset()
        agent.sync_params()
        for timestep in tqdm.tqdm(range(self.initial_timestep, self.timesteps), disable=self.disable_progressbar, file=sys.stdout):
            agent.pre_interaction(timestep=timestep, timesteps=self.timesteps)
            with torch.no_grad():
                actions = agent.act(states, timestep=timestep, timesteps=self.timesteps)[0]
                next_states, rewards, terminated, truncated, infos = self.env.step(actions)
                if not self.headless:
                    self.env.render()
                agent.record_transition(states=states, actions=actions, rewards=rewards, next_states=next_states,
                                        terminated=terminated, truncated=truncated, infos=infos,
                                        timestep=timestep, timesteps=self.timesteps)
            agent.post_interaction(timestep=timestep, timesteps=self.timesteps)
            states = next_states
        if agent.write_interval > 0:
            agent.writer.close()

"""
음표 <-> 손 배정: 악보 음표마다 담당 손 (스티킹 플래너), 손별 다음 음표, 가상 타격

NoteAssigner 가 플래너와 손별 상태를 들고, 정책 스텝마다 step() 한 번 (타격 판정 뒤, 보상 전)
ScoreMatcher 와는 메서드로만 주고받음: 새 배정 쓰기 (set_target_arm), 음표·담당 손 읽기 (notes_at), 맞혔는지 묻기 (is_matched)
"""

from __future__ import annotations

import torch                                                    # pyright: ignore[reportMissingImports]

from .score_matcher import ScoreMatcher
from .sticking_planner import StickingPlanner, StickingPlannerCfg


class NoteAssigner:
    def __init__(self, planner_cfg: StickingPlannerCfg, step_dt: float, drum_names: list[str], num_events: int, max_lookahead_step: int,
                 episode_length_step: int, num_envs: int, device):
        N = num_envs
        self.max_lookahead_step = max_lookahead_step
        self.episode_length_step = episode_length_step
        self.planner = StickingPlanner(
            cfg=planner_cfg,
            step_dt=step_dt,
            drum_names=drum_names,
            num_events=num_events,
            max_lookahead_step=max_lookahead_step,
            episode_length_step=episode_length_step,
            num_envs=N,
            device=device,
        )
        self.arm_idx = torch.tensor([0, 1], device=device).view(1, 2, 1)                  # 손 번호 [왼손, 오른손]
        self.last_hit_step = torch.full((N, 2), -10000, dtype=torch.long, device=device)   # 손별 마지막 (가상) 타격 스텝 (플래너 입력)
        self.drum = torch.zeros((N, 2), dtype=torch.long, device=device)   # 손별 다음 음표 드럼 [왼손, 오른손]
        self.t = torch.ones((N, 2), device=device)                          # 손별 다음 음표까지 남은 시간 (0~1, 없으면 1)
        self.grade = torch.zeros((N, 2), device=device)                     # 손별 다음 음표 악보 세기 1~7 (없으면 0)
        self.valid = torch.zeros((N, 2), dtype=torch.bool, device=device)   # 손별 다음 음표 있음

    def step(self, score: ScoreMatcher, steps: torch.Tensor, next_hits: torch.Tensor, tip_pos: torch.Tensor, tip_vel: torch.Tensor,
             drum_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 반환: 가상 타격 (N, 2, M), 손별 다음 음표를 이미 맞혔는지 (N, 2). 손별 다음 음표는 self.drum / t / valid / grade
        virtual = self.virtual_hits(score, steps)                        # 지난 스텝에 확정된 배정 기준
        torch.where(virtual.any(dim=-1), steps[:, None].expand(-1, 2), self.last_hit_step, out=self.last_hit_step)
        plan = self.planner.schedule(steps, next_hits, tip_pos, tip_vel, drum_pos, self.last_hit_step)
        ev_arm, ev_off = plan.ev_arm, plan.ev_off
        score.set_target_arm(steps, ev_arm, ev_off)                       # 새 배정을 판정 표에 (다음 매칭·가상 타격이 씀)
        for buf, val in zip((self.drum, self.t, self.valid, self.grade), self._next_notes(ev_arm, next_hits)):
            buf.copy_(val)
        return virtual, self._already_matched(score, steps)

    def reset(self, env_ids: torch.Tensor):
        self.planner.reset(env_ids)
        self.last_hit_step[env_ids] = -10000
        self.valid[env_ids] = False                 # 리셋 직후 첫 관측은 "배정 없음"
        self.t[env_ids] = 1.0
        self.grade[env_ids] = 0.0

    def virtual_hits(self, score: ScoreMatcher, steps: torch.Tensor) -> torch.Tensor:
        # 가상 타격 (N, 2, M) [왼손, 오른손]: 이번 스텝 음표를 플래너가 확정한 담당 손이 쳤다고 간주
        # (정렬 학습용: 실제로 치지 않아도 손별 직전 드럼, 마지막 타격 시각이 실제 연주 순서대로 바뀌게)
        note, owner = score.notes_at(steps)                                      # (N, M), 담당 손은 플래너가 0.2초 전에 확정
        owner = torch.where(owner < 0, torch.ones_like(owner), owner)         # 미배정이면 오른손 (실제로는 안 생김)
        return note[:, None] & (owner[:, None] == self.arm_idx)

    @staticmethod
    def _next_notes(ev_arm: torch.Tensor, next_hits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # 플래너 배정 ev_arm (N, K, M) (이벤트별 드럼 담당 손, -1 없음) + 다음 음표 next_hits (N, K, M+2)
        # -> 손별 가장 이른 음표: 드럼 (N, 2), 남은 시간 0~1 (N, 2, 없으면 1), 있음 (N, 2), 악보 세기 (N, 2, 없으면 0)
        N, K, M = ev_arm.shape
        mask = ev_arm.unsqueeze(1) == torch.arange(2, device=ev_arm.device).view(1, 2, 1, 1)   # (N, 2, K, M) 손 a 가 이벤트 k 에서 맡은 드럼
        has = mask.any(dim=-1)                                                   # (N, 2, K)
        valid = has.any(dim=-1)                                                  # (N, 2)
        k0 = has.int().argmax(dim=-1)                                            # (N, 2) 손별 가장 이른 이벤트 (argmax = 첫 번째 최대)
        m0 = mask.gather(2, k0[:, :, None, None].expand(N, 2, 1, M))[:, :, 0]   # (N, 2, M) 그 이벤트에서 맡은 드럼
        nh = next_hits.gather(1, k0.view(N, 2, 1).expand(N, 2, M + 2))            # (N, 2, M+2) 그 이벤트의 다음 음표 행
        drum = torch.where(valid, m0.int().argmax(dim=-1), 0)
        t = torch.where(valid, nh[:, :, M], 1.0)
        grade = torch.where(valid, (nh[:, :, :M] * m0.float()).amax(dim=-1), 0.0)   # next_hits 앞 M칸 = 악보 값 = 세기
        return drum, t, valid, grade

    def _already_matched(self, score: ScoreMatcher, steps: torch.Tensor) -> torch.Tensor:
        # 손별 다음 음표를 이미 (일찍) 맞혔는지 (N, 2): 음표 스텝 = 현재 + 남은 시간 × (미리보기 - 1)
        # (일찍 맞힌 뒤 음표 시각까지 근접·진척 보상 끄기용)
        note_step = (steps.long()[:, None] + torch.round(self.t * (self.max_lookahead_step - 1)).long()).clamp(0, self.episode_length_step - 1)
        return score.is_matched(note_step, self.drum) & self.valid

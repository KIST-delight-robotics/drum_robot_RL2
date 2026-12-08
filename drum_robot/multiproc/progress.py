"""
학습 진행 상황: 학습 rank 가 파일에 쓰고 launcher 가 읽어 화면에 출력 (worker 출력은 로그 파일로만 감)

ProgressState    학습 rank 가 알리는 상태: timestep, 쓴 시각, 최근 끝난 에피소드 평균 보상, 마지막 체크포인트
ProgressFile     작업 디렉터리의 progress.json 에 ProgressState 를 통째로 덮어씀
                 속도는 쓴 쪽 시각으로 잼 (읽는 간격·쓰는 간격이 어긋나도 정확)
ProgressReporter launcher 감시 루프에서 불림
                 - 갱신 줄 (화면이 터미널일 때만): 맨 아래 한 줄을 live_interval_s 마다 덮어씀
                 - 고정 줄: interval_s 마다 한 줄 남김 (파일로 보낼 때는 이것만)
                 내용: 스텝·진행률, 에피소드 평균 보상, 최근 속도 (RECENT_S 초 평균, 바로 반응), env-스텝/s, 남은 예상 시간
                 체크포인트가 새로 저장되면 고정 줄 한 줄 (경로)
                 남은 예상 시간·평균 속도 = 처음 진행을 본 뒤 전체 평균 (초기화 제외, PPO 업데이트 포함 -> 흔들리지 않음)
                 다른 메시지를 출력하기 전에 clear() 로 갱신 줄을 지움 (섞여 찍히지 않게)
"""

from __future__ import annotations

import collections
import dataclasses
import datetime
import json
import os
import sys
import time

RECENT_S = 10.0         # 최근 속도를 재는 구간 [s] (PPO 업데이트 여러 번이 섞이는 길이)
LIVE_INTERVAL_S = 2.0   # 갱신 줄 간격 [s]


@dataclasses.dataclass
class ProgressState:
    timestep: int                       # 끝낸 스텝 수
    timesteps: int                      # 전체 스텝 수
    time: float                         # 쓴 시각 (time.time)
    episode_return: float | None        # 최근 끝난 에피소드 평균 보상 (skrl "Reward / Total reward (mean)" 과 같은 값), 아직 없으면 None
    checkpoint: str | None              # 마지막으로 저장한 체크포인트 (경로 설명), 아직 없으면 None


class ProgressFile:
    def __init__(self, work_dir: str):
        self.path = os.path.join(work_dir, "progress.json")

    def write(self, state: ProgressState):
        # 임시 파일에 쓰고 바꿔 끼움: 읽는 쪽이 반쯤 쓴 파일을 보지 않음
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(dataclasses.asdict(state), f)
        os.replace(tmp, self.path)

    def read(self) -> ProgressState | None:
        if not os.path.exists(self.path):
            return None
        return ProgressState(**json.load(open(self.path)))


class ProgressReporter:
    def __init__(self, progress: ProgressFile, total_envs: int, interval_s: float, live: bool):
        self.progress = progress
        self.total_envs = total_envs                    # 스텝 하나 = 전체 env 가 한 번씩
        self.interval_s = interval_s
        self.live = live
        self.start: tuple[float, int] | None = None     # (쓴 시각, timestep) 처음 본 진행
        self.recent: collections.deque[tuple[float, int]] = collections.deque()   # (쓴 시각, timestep) 최근 RECENT_S 초
        self.last_read = 0.0
        self.last_line = 0.0
        self.checkpoint: str | None = None              # 마지막으로 알린 체크포인트
        self.shown = False                              # 갱신 줄이 화면에 있음

    def update(self, final: bool = False):
        # 감시 루프마다 불림 (읽기는 LIVE_INTERVAL_S 마다). final: 학습이 끝남 -> 마지막 상태를 고정 줄로
        now = time.time()
        if now - self.last_read < LIVE_INTERVAL_S and not final:
            return
        self.last_read = now
        p = self.progress.read()
        if p is None:
            return
        done, total, t = p.timestep, p.timesteps, p.time
        if p.checkpoint != self.checkpoint:
            self.clear()
            print(f"[launcher] checkpoint saved: {p.checkpoint}", flush=True)
            self.checkpoint = p.checkpoint
        if self.start is None:
            self.start, self.last_line = (t, done), now
        if not self.recent or t > self.recent[-1][0]:
            self.recent.append((t, done))
        while t - self.recent[0][0] > RECENT_S:
            self.recent.popleft()
        if t <= self.start[0]:                          # 속도를 잴 구간이 아직 없음
            return
        text = self._text(t, done, total, p.episode_return)
        if now - self.last_line >= self.interval_s or final:
            self.clear()
            print(f"[launcher] {text}", flush=True)
            self.last_line = now
        if self.live and not final:
            sys.stdout.write(f"\r\033[K[progress] {text}")
            sys.stdout.flush()
            self.shown = True

    def clear(self):
        # 갱신 줄 지우기 (다른 메시지 출력 전, 끝날 때)
        if self.shown:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
            self.shown = False

    def _text(self, t: float, done: int, total: int, episode_return: float | None) -> str:
        # t: 마지막으로 쓴 시각
        avg = (done - self.start[1]) / (t - self.start[0])
        t0, s0 = self.recent[0]
        rate = (done - s0) / (t - t0) if t > t0 else avg
        eta = (total - done) / avg if avg > 0 else None
        fmt = lambda s: str(datetime.timedelta(seconds=int(s))) if s is not None else "?"
        ret = f"{episode_return:.2f}" if episode_return is not None else "-"
        return (f"step {done:,} / {total:,} ({done / total * 100:.1f}%) | return {ret} | {rate:.1f} steps/s (avg {avg:.1f}) = "
                f"{rate * self.total_envs / 1e3:.0f}k env-steps/s | ETA {fmt(eta)}")

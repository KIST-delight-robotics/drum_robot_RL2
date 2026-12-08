"""
학습 진행 상황: 학습 rank 가 파일에 쓰고 launcher 가 읽어 화면에 출력 (worker 출력은 로그 파일로만 감)

ProgressFile     작업 디렉터리의 progress.txt = "지금 timestep 전체 timesteps" (통째로 덮어씀)
ProgressReporter launcher 감시 루프에서 일정 간격으로: 진행률, 속도 (스텝/s, env-스텝/s), 경과 시간, 남은 예상 시간
                 속도 = 처음 진행을 본 뒤의 평균 (초기화 시간 제외, PPO 업데이트 시간 포함)
"""

from __future__ import annotations

import datetime
import os
import time


class ProgressFile:
    def __init__(self, work_dir: str):
        self.path = os.path.join(work_dir, "progress.txt")

    def write(self, timestep: int, timesteps: int):
        # 임시 파일에 쓰고 바꿔 끼움: 읽는 쪽이 반쯤 쓴 파일을 보지 않음
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            f.write(f"{timestep} {timesteps}")
        os.replace(tmp, self.path)

    def read(self) -> tuple[int, int] | None:
        if not os.path.exists(self.path):
            return None
        done, total = open(self.path).read().split()
        return int(done), int(total)


class ProgressReporter:
    def __init__(self, progress: ProgressFile, total_envs: int, interval_s: float):
        self.progress = progress
        self.total_envs = total_envs                # 스텝 하나 = 전체 env 가 한 번씩
        self.interval_s = interval_s
        self.start: tuple[float, int] | None = None   # (시각, timestep) 처음 본 진행
        self.last_print = 0.0

    def poll(self) -> str | None:
        # 출력할 때가 됐으면 한 줄, 아니면 None
        now = time.time()
        if now - self.last_print < self.interval_s:
            return None
        p = self.progress.read()
        if p is None:
            return None
        done, total = p
        if self.start is None:
            self.start = (now, done)
            self.last_print = now                   # 첫 줄은 한 간격 뒤 (속도를 잴 구간이 있어야 함)
            return None
        self.last_print = now
        elapsed = now - self.start[0]
        rate = (done - self.start[1]) / elapsed if elapsed > 0 else 0.0
        eta = (total - done) / rate if rate > 0 else float("inf")
        fmt = lambda s: str(datetime.timedelta(seconds=int(s))) if s != float("inf") else "?"
        return (f"step {done:,} / {total:,} ({done / total * 100:.1f}%) | {rate:.1f} steps/s = {rate * self.total_envs / 1e3:.0f}k env-steps/s"
                f" | elapsed {fmt(elapsed)} | ETA {fmt(eta)}")

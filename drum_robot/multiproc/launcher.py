"""
Single GPU + Multi Process 실행: launcher (Isaac Sim 없음) 가 MPS 데몬과 worker K 개를 띄우고 끝까지 감시

launcher
  1) MPS 데몬 (cfg.mps) 시작: 지정 GPU 전용, 사용자 전용 파이프 디렉터리
  2) worker 를 rank 순서대로 하나씩 실행: 앞 rank 가 준비 (WorkerArgs.mark_ready) 해야 다음을 띄움
     (Isaac Sim 여러 개를 동시에 초기화하면 크래시가 난 적이 있음, 원인 미확정)
  3) 감시: 학습 진행 상황 출력 (ProgressReporter: 터미널이면 갱신 줄 + 일정 간격 고정 줄). 하나라도 비정상 종료하면 나머지 전부 종료. launcher 가 중단돼도 (Ctrl+C, SIGTERM) 같음
     실패한 worker 의 원인을 화면에 출력: 예외 요약 (error_{rank}.txt), 없으면 (시그널·크래시) 종료 원인 + 로그 끝부분
  4) 정리 (항상): worker 프로세스 그룹 전부 SIGKILL, MPS 데몬 종료
worker 는 GPU 를 UUID 로 지정받아 (CUDA_VISIBLE_DEVICES) 자기 안에서는 cuda:0 하나만 봄
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Callable

from .mps_daemon import MpsDaemon
from .progress import ProgressFile, ProgressReporter

LOG_TAIL_LINES = 15     # 예외 요약이 없을 때 보여 줄 worker 로그 끝 줄 수


@dataclass
class MultiProcCfg:
    num_procs: int = 2              # worker 프로세스 수 K (rank 0 = 학습 + 수집)
    envs_per_proc: int = 2048       # 프로세스당 env 수 N (전체 K·N)
    gpu: int = 0                    # 모든 worker 가 쓰는 GPU 번호 (nvidia-smi 번호)
    mps: bool = True                # MPS 데몬 (서로 다른 프로세스 커널 동시 실행)
    init_timeout_s: float = 900.0   # worker 하나 초기화 제한 시간
    progress_interval_s: float = 600.0  # 학습 진행 고정 줄 간격 (터미널이면 갱신 줄은 따로 2 초마다)


class WorkerArgs:
    # worker 쪽: launcher 가 넘긴 인자 (--mp_rank 등) 와 준비 완료 신호
    @staticmethod
    def add_args(parser):
        parser.add_argument("--mp_rank", type=int, required=True)
        parser.add_argument("--mp_procs", type=int, required=True)
        parser.add_argument("--mp_envs", type=int, required=True)
        parser.add_argument("--mp_port", type=int, required=True)
        parser.add_argument("--mp_dir", type=str, required=True)

    def __init__(self, args):
        self.rank, self.num_procs, self.envs_per_proc = args.mp_rank, args.mp_procs, args.mp_envs
        self.port, self.dir = args.mp_port, args.mp_dir

    def mark_ready(self):
        # 초기화 끝 (다음 rank 를 띄워도 됨)
        open(os.path.join(self.dir, f"ready_{self.rank}"), "w").write(str(os.getpid()))

    def run(self, main: Callable[[], None]):
        # worker 본문 실행 -> 종료 코드로 결과를 알림 (Isaac Sim 은 끝날 때 파이썬 예외를 삼키고 0 으로 끝내서 launcher 가 실패를 못 봄)
        # 실패하면 원래 예외 요약을 error_{rank}.txt 로 (launcher 가 화면에 출력)
        try:
            main()
        except BaseException as e:
            traceback.print_exc()
            sys.stdout.flush(); sys.stderr.flush()
            with open(os.path.join(self.dir, f"error_{self.rank}.txt"), "w") as f:
                f.write(self._summary(e))
            os._exit(1)
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)


    @staticmethod
    def _summary(e: BaseException) -> str:
        # hydra 는 예외를 출력한 뒤 SystemExit 로 바꿔 던짐 -> 예외 사슬에서 SystemExit 가 아닌 원래 예외를 찾음
        root = e
        while isinstance(root, SystemExit) and (root.__cause__ or root.__context__):
            root = root.__cause__ or root.__context__
        tb = traceback.extract_tb(root.__traceback__)
        where = f"  at {tb[-1].filename}:{tb[-1].lineno} ({tb[-1].name})\n" if tb else ""
        return f"{type(root).__name__}: {root}\n{where}"


class ProcessLauncher:
    def __init__(self, cfg: MultiProcCfg, worker_cmd: Callable[[list[str]], list[str]], work_dir: str):
        # worker_cmd(mp_args) -> worker 실행 명령 (mp_args = --mp_rank ... 를 끼워 넣을 자리)
        self.cfg = cfg
        self.worker_cmd = worker_cmd
        self.work_dir = work_dir
        self.procs: list[subprocess.Popen] = []
        self.reporter: ProgressReporter | None = None    # 감시 중에만
        self.mps = MpsDaemon(cfg.gpu, os.path.join(work_dir, "mps")) if cfg.mps else None

    @staticmethod
    def _free_port() -> int:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def _env(self) -> dict[str, str]:
        if self.mps:
            return self.mps.client_env()
        uuid = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", str(self.cfg.gpu)],
                              capture_output=True, text=True, check=True).stdout.strip()
        return dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)

    def _log(self, msg: str):
        if self.reporter:
            self.reporter.clear()
        print(f"[launcher] {msg}", flush=True)

    def _kill_all(self):
        for p in self.procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for p in self.procs:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass

    def run(self) -> int:
        # 반환: 0 = 모든 worker 정상 종료
        os.makedirs(self.work_dir, exist_ok=True)
        prev = {s: signal.signal(s, self._on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
        code = 1
        try:
            if self.mps:
                self.mps.start()
                self._log(f"MPS daemon started: GPU {self.cfg.gpu} ({self.mps.uuid})")
            env, port = self._env(), self._free_port()
            for r in range(self.cfg.num_procs):
                mp_args = ["--mp_rank", str(r), "--mp_procs", str(self.cfg.num_procs), "--mp_envs", str(self.cfg.envs_per_proc),
                           "--mp_port", str(port), "--mp_dir", self.work_dir]
                log = open(os.path.join(self.work_dir, f"worker_{r}.log"), "w")
                self.procs.append(subprocess.Popen(self.worker_cmd(mp_args), env=env, stdout=log, stderr=subprocess.STDOUT,
                                                   start_new_session=True))
                if not self._wait_ready(r):
                    return code
                self._log(f"worker {r} ready (pid {self.procs[r].pid})")
            code = self._watch()
            return code
        finally:
            self._kill_all()
            if self.mps:
                clients = self.mps.connected_clients()
                self.mps.stop()
                self._log(f"MPS daemon stopped (client connections in server log: {clients})")
            for s, h in prev.items():
                signal.signal(s, h)
            self._log(f"exit code {code}, worker logs {self.work_dir}")

    def _on_signal(self, signum, frame):
        raise KeyboardInterrupt(f"received signal {signum}")

    def _report(self, rank: int, code: int):
        # 실패한 worker 의 원인: 예외 요약, 없으면 종료 원인 + 로그 마지막 줄들
        err = os.path.join(self.work_dir, f"error_{rank}.txt")
        if os.path.exists(err):
            self._log(f"worker {rank} error:\n{open(err).read().rstrip()}")
            return
        why = f"killed by {signal.Signals(-code).name}" if code < 0 else f"exit code {code}"
        lines = open(os.path.join(self.work_dir, f"worker_{rank}.log"), errors="replace").read().replace("\r", "\n").splitlines()
        tail = "\n".join(l for l in lines if l.strip())[-3000:].splitlines()[-LOG_TAIL_LINES:]
        self._log(f"worker {rank} {why} (no Python exception), last log lines:\n" + "\n".join(tail))

    def _wait_ready(self, r: int) -> bool:
        t = time.time()
        while not os.path.exists(os.path.join(self.work_dir, f"ready_{r}")):
            if self.procs[r].poll() is not None:
                self._log(f"worker {r} exited during init (code {self.procs[r].returncode})")
                self._report(r, self.procs[r].returncode)
                return False
            dead = [k for k, p in enumerate(self.procs[:r]) if p.poll() is not None]
            if dead:
                self._log(f"worker {dead} exited while worker {r} was initializing")
                return False
            if time.time() - t > self.cfg.init_timeout_s:
                self._log(f"worker {r} init timed out")
                return False
            time.sleep(0.2)
        return True

    def _watch(self) -> int:
        self.reporter = ProgressReporter(ProgressFile(self.work_dir), self.cfg.num_procs * self.cfg.envs_per_proc,
                                         self.cfg.progress_interval_s, live=sys.stdout.isatty())
        while True:
            self.reporter.update()
            codes = [p.poll() for p in self.procs]
            bad = [(k, c) for k, c in enumerate(codes) if c not in (None, 0)]
            if bad:
                self._log(f"worker failed [(rank, exit code)] {bad} -> stopping all")
                for k, c in bad:
                    self._report(k, c)
                return 1
            if all(c == 0 for c in codes):
                self.reporter.update(final=True)
                return 0
            time.sleep(0.2)


def python_worker(script: str, extra: list[str]) -> Callable[[list[str]], list[str]]:
    # 같은 가상환경 파이썬으로 script 실행 (worker 명령 만들기)
    return lambda mp_args: [sys.executable, script, *mp_args, *extra]

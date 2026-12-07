"""
MPS 데몬: GPU 하나 전용, 사용자 전용 파이프 디렉터리 (이 디렉터리를 쓰는 우리 프로세스만 연결, 다른 사용자 작업과 무관)
데몬은 지정 GPU 만 보이게 띄움 -> 데몬 안에서 그 GPU 번호가 0 으로 다시 매겨짐 -> 클라이언트는 UUID 로 지정
start() 로 띄우고 stop() 으로 반드시 내림 (with 문 지원). 클라이언트 프로세스 환경은 client_env()
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time


class MpsDaemon:
    def __init__(self, gpu_index: int, work_dir: str):
        self.gpu_index = gpu_index
        self.pipe_dir = os.path.join(work_dir, "pipe")
        self.log_dir = os.path.join(work_dir, "log")
        self.uuid = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", str(gpu_index)],
                                   capture_output=True, text=True, check=True).stdout.strip()
        self.running = False

    def _env(self) -> dict[str, str]:
        return dict(os.environ, CUDA_MPS_PIPE_DIRECTORY=self.pipe_dir, CUDA_MPS_LOG_DIRECTORY=self.log_dir)

    def client_env(self) -> dict[str, str]:
        # 클라이언트 (worker) 프로세스 환경: 같은 파이프 디렉터리 + GPU 는 UUID 로
        return dict(self._env(), CUDA_VISIBLE_DEVICES=self.uuid)

    def control(self, command: str) -> str:
        return subprocess.run(["nvidia-cuda-mps-control"], input=command + "\n", capture_output=True, text=True,
                              env=self._env(), timeout=30).stdout.strip()

    def server_pids(self) -> list[int]:
        return [int(x) for x in self.control("get_server_list").split() if x.isdigit()]

    def start(self):
        if os.path.exists(os.path.join(self.pipe_dir, "control")):
            raise RuntimeError(f"An MPS daemon already exists in this pipe directory: {self.pipe_dir}")
        shutil.rmtree(self.pipe_dir, ignore_errors=True)
        os.makedirs(self.pipe_dir); os.makedirs(self.log_dir, exist_ok=True)
        subprocess.run(["nvidia-cuda-mps-control", "-d"], env=dict(self._env(), CUDA_VISIBLE_DEVICES=str(self.gpu_index)), check=True)
        t = time.time()
        while not os.path.exists(os.path.join(self.pipe_dir, "control")):
            if time.time() - t > 10:
                raise RuntimeError("MPS daemon did not start")
            time.sleep(0.05)
        self.running = True

    def stop(self):
        if not self.running:
            return
        self.control("quit")
        t = time.time()
        while os.path.exists(os.path.join(self.pipe_dir, "control")) and time.time() - t < 10:
            time.sleep(0.05)
        self.running = False

    def connected_clients(self) -> int:
        # 서버 로그에 기록된 클라이언트 연결 수 (MPS 적용 확인용)
        path = os.path.join(self.log_dir, "server.log")
        return sum("connected" in line for line in open(path)) if os.path.exists(path) else 0

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

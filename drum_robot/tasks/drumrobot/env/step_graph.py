"""
CUDA Graph: 행동·물리 스텝·보상·관측 계산 (_compute_action / _compute_substep / _compute_rewards / _compute_observations) 을
한 번 캡처해 두고 매 스텝 다시 실행 (replay)

정책 스텝마다 커널 수백~천 개를 파이썬이 하나씩 넣는 CPU 시간 (실행 1개 10~15 µs) 을 replay 한 번으로 줄임
조건 (계산 함수 쪽에서 지킴):
  - 입력·상태는 고정 주소 텐서 (시뮬레이터 값은 SimInputs 로 복사, 상태는 제자리 갱신)
  - GPU -> CPU 동기화 없음, 파이썬 상태 바꾸지 않음 (replay 때는 파이썬 코드가 돌지 않음)
  - 출력은 replay 마다 같은 메모리에 덮어씀 -> 다음 스텝까지 남겨야 하는 값은 부르는 쪽이 복사

순서: 처음 warmup_steps 번은 별도 CUDA stream 에서 그대로 실행 (실제 스텝, PyTorch 권장 warm-up) -> 다음 호출에서 캡처
     (캡처는 커널을 기록만 하고 실행하지 않음) -> 바로 replay = 그 스텝 실행. 그래서 상태가 두 번 갱신되는 스텝이 없음

캡처 직후 점검: 파이썬 코드는 캡처 때 한 번만 돌고 replay 때는 안 돎 -> 상태를 새 텐서로 바꿔 끼우거나 (self.x = 새 텐서:
Graph 는 옛 주소를 계속 씀) 파이썬 숫자를 바꾸는 (replay 때 안 바뀜) 코드는 캡처 전후를 비교하면 전부 드러남.
env 에서 닿는 우리 객체 (drum_robot.*) 의 텐서 주소와 파이썬 숫자가 하나라도 바뀌었으면 멈춤
"""

from __future__ import annotations

import functools
from typing import Any, Callable

import torch                                                    # pyright: ignore[reportMissingImports]
from isaaclab.utils import configclass                          # pyright: ignore[reportMissingImports]


@configclass
class StepGraphCfg:
    enabled: bool = True        # 행동·물리 스텝·보상·관측 계산을 CUDA Graph 로. 환경 안쪽에 hook 을 걸거나 텐서를 바꿔 끼우는 테스트는 False (replay 때 hook 이 안 불림)
                                # 매 호출 때 읽음: 만든 뒤 첫 스텝 전에 꺼도 됨 (align_record)
    warmup_steps: int = 1       # 캡처 전 별도 stream 에서 그대로 실행하는 횟수 (실제 스텝)


def _snapshot(root: Any) -> dict[str, tuple]:
    # 경로 -> ("tensor", id, 주소) / ("num", 값). root 의 속성과, 거기서 닿는 drum_robot.* 객체·dict·list 안쪽 (StepGraph 제외)
    out: dict[str, tuple] = {}
    seen: set[int] = set()

    def rec(obj: Any, path: str, depth: int):
        if torch.is_tensor(obj):
            out[path] = ("tensor", id(obj), obj.data_ptr())
        elif isinstance(obj, (bool, int, float)):
            out[path] = ("num", obj)
        elif depth > 6 or id(obj) in seen or isinstance(obj, StepGraph):
            return
        elif isinstance(obj, dict):
            seen.add(id(obj))
            for k, v in obj.items():
                rec(v, f"{path}[{k!r}]", depth + 1)
        elif isinstance(obj, (list, tuple)):
            seen.add(id(obj))
            for i, v in enumerate(obj):
                rec(v, f"{path}[{i}]", depth + 1)
        elif (depth == 0 or (type(obj).__module__ or "").startswith("drum_robot")) and hasattr(obj, "__dict__"):
            seen.add(id(obj))
            for k, v in vars(obj).items():
                rec(v, f"{path}.{k}" if path else k, depth + 1)

    rec(root, "", 0)
    return out


class StepGraph:
    def __init__(self, cfg: StepGraphCfg, fn: Callable, root: Any, device):
        # root: 캡처 직후 점검 대상의 뿌리 (env)
        self.cfg = cfg
        self.fn = fn
        self.name = f"{fn.func.__name__}{fn.args}" if isinstance(fn, functools.partial) else fn.__name__   # 오류 메시지용
        self.root = root
        self.device = device
        self.calls = 0
        self.graph: torch.cuda.CUDAGraph | None = None
        self.out = None                                         # 캡처 때 만든 출력 (replay 가 같은 메모리에 덮어씀)
        self.stream = torch.cuda.Stream(device=device)            # warm-up 용 별도 stream

    def __call__(self):
        if not self.cfg.enabled:
            return self.fn()
        if self.calls < self.cfg.warmup_steps:
            self.calls += 1
            cur = torch.cuda.current_stream(self.device)
            self.stream.wait_stream(cur)
            with torch.cuda.stream(self.stream):
                out = self.fn()
            cur.wait_stream(self.stream)
            return out
        if self.graph is None:
            before = _snapshot(self.root)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self.fn()
            after = _snapshot(self.root)
            changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
            if changed:
                raise RuntimeError(f"CUDA Graph 캡처 중 상태가 바뀜 (제자리 갱신·GPU 텐서로 바꿔야 함, {self.name}): {changed}")
        self.graph.replay()
        return self.out

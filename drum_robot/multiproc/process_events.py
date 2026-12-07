"""
rank 별 IPC 이벤트: 프로세스 사이 GPU 연산 완료 신호 (CPU 를 멈추지 않음)
signal(): 지금 스트림에 내 이벤트 기록 (그 앞에 넣은 GPU 작업이 끝나면 완료)
wait(k):  지금 스트림이 rank k 의 마지막 기록이 끝날 때까지 다음 커널을 실행하지 않게 함
이벤트는 만든 프로세스만 기록하고, 다른 프로세스는 핸들로 열어서 기다리기만 함
같은 이벤트를 반복해서 다시 기록해도 됨: wait 는 그 시점까지 마지막으로 기록된 것을 기다림 (barrier 로 순서를 맞춘 뒤 부를 것)
"""

from __future__ import annotations

import torch

from .control_channel import ControlChannel


class ProcessEvents:
    def __init__(self, channel: ControlChannel, device: torch.device):
        self.rank = channel.rank
        self.own = torch.cuda.Event(interprocess=True)
        handles = channel.all_gather(self.own.ipc_handle())
        self.events = [self.own if k == self.rank else torch.cuda.Event.from_ipc_handle(device, h) for k, h in enumerate(handles)]

    def signal(self, stream: torch.cuda.Stream | None = None):
        self.own.record(stream or torch.cuda.current_stream())

    def wait(self, rank: int, stream: torch.cuda.Stream | None = None):
        (stream or torch.cuda.current_stream()).wait_event(self.events[rank])

    def wait_all(self, stream: torch.cuda.Stream | None = None):
        for k in range(len(self.events)):
            self.wait(k, stream)

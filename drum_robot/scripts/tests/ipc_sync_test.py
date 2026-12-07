"""
[검증] Single GPU + Multi Process 기본 구성 요소: MPS 위에서 CUDA IPC 공유 버퍼 + IPC 이벤트 동기화 (Isaac Sim 없음)

구성 (drum_robot/multiproc): ControlChannel (gloo, CPU 신호만), SharedTensors (CUDA IPC), ProcessEvents (IPC 이벤트), MpsDaemon
rank 0 = 학습 프로세스 + 수집, rank 1..K-1 = 수집. 같은 버퍼·이벤트를 --iters 번 재사용

iteration 하나 (실제 학습의 rollout -> 업데이트 -> 파라미터 배포와 같은 순서)
  수집 (모든 rank): 학습 이벤트 대기 -> 받은 파라미터 검사 -> GPU 지연 -> 자기 구간에 (it, rank, 위치) 값 기록 -> 내 이벤트 -> CPU 지연 -> barrier
  학습 (rank 0):    모든 rank 이벤트 대기 -> 버퍼 읽기 -> GPU 지연 (업데이트 흉내) -> 검사 (읽은 값 = 완료된 값인지,
                    읽는 동안 덮어써지지 않았는지) -> 파라미터 기록 -> 내 이벤트 -> barrier
불일치 개수는 GPU 에 누적 (iteration 중 CPU 동기화 없음), 끝에 한 번 모음

대조군 (--no_event): 이벤트 대기 없이 barrier 만 -> 불일치가 나와야 정상 (테스트가 race 를 잡는다는 증거)

실행 (레포 루트에서, 가상환경 켜고): python drum_robot/scripts/tests/ipc_sync_test.py --gpu 1
  옵션: --procs 3 --iters 200 --gpu 1 (유휴 GPU 로)
결과: 이벤트 동기화 모드 불일치 0, 대조군 불일치 > 0 이면 통과
"""

import argparse
import ast
import os
import random
import signal
import subprocess
import sys
import tempfile
import time

p = argparse.ArgumentParser()
p.add_argument("--procs", type=int, default=3)
p.add_argument("--iters", type=int, default=200)
p.add_argument("--gpu", type=int, default=1, help="GPU for the MPS daemon (one no other user is on)")
p.add_argument("--rank", type=int, default=None, help="(internal) run as worker")
p.add_argument("--port", type=int, default=None)
p.add_argument("--no_event", action="store_true")
p.add_argument("--out", default=None)
args = p.parse_args()


def worker():
    import torch
    from drum_robot.multiproc.control_channel import ControlChannel
    from drum_robot.multiproc.process_events import ProcessEvents
    from drum_robot.multiproc.shared_tensors import SharedTensors

    K, r = args.procs, args.rank
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    ch = ControlChannel(r, K, args.port)
    T, N, F, P = 64, 1024, 64, 100_000                    # rollout 길이, rank 당 env, 특징 수, 파라미터 수
    shared = SharedTensors(ch, {"rollout": ((T, K * N, F), torch.float32), "params": ((P,), torch.float32)}, dev, fill=-1.0)
    buf, par = shared["rollout"], shared["params"]
    ev = ProcessEvents(ch, dev)
    rng = random.Random(1000 + r)
    mine = slice(r * N, (r + 1) * N)
    base = torch.arange(T * N * F, device=dev, dtype=torch.float32).view(T, N, F) % 1000
    par_base = torch.arange(P, device=dev, dtype=torch.float32) % 997
    bad_buf = torch.zeros((), device=dev, dtype=torch.long)
    bad_par = torch.zeros((), device=dev, dtype=torch.long)

    for it in range(args.iters):
        if it > 0:
            if not args.no_event:
                ev.wait(0)                                           # 직전 업데이트 끝 (파라미터 공개 + 버퍼 다 읽음)
            bad_par += (par != par_base + (it - 1) * 1e4).sum()
        torch.cuda._sleep(rng.randint(0, 3_000_000))                 # GPU 지연: 기록이 늦게 끝나게
        buf[:, mine].copy_(base + it * 1e4 + r * 1e3)
        ev.signal()
        time.sleep(rng.random() * 0.002)                             # CPU 지연
        ch.barrier()
        if r == 0:
            if not args.no_event:
                ev.wait_all()
            snap = buf.clone()                                       # 업데이트가 읽는 시점
            torch.cuda._sleep(rng.randint(0, 6_000_000))             # 업데이트 계산 흉내
            for k in range(K):
                want = base + it * 1e4 + k * 1e3
                sl = slice(k * N, (k + 1) * N)
                bad_buf += (snap[:, sl] != want).sum()               # 기록 완료 전에 읽었는지
                bad_buf += (buf[:, sl] != want).sum()                # 읽는 동안 다음 iteration 이 덮어썼는지
            par.copy_(par_base + it * 1e4)
            ev.signal()
        ch.barrier()
    if r != 0:
        if not args.no_event:
            ev.wait(0)
        bad_par += (par != par_base + (args.iters - 1) * 1e4).sum()
    torch.cuda.synchronize()
    res = ch.all_gather((r, int(bad_buf), int(bad_par)))
    if r == 0:
        open(args.out, "w").write(repr(res))
    ch.barrier()
    ch.close()


def launch():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    from drum_robot.multiproc.mps_daemon import MpsDaemon

    work = tempfile.mkdtemp(prefix="ipc_sync_test_")
    passed = True
    with MpsDaemon(args.gpu, os.path.join(work, "mps")) as mps:
        print(f"MPS daemon: GPU {args.gpu} ({mps.uuid}), connections before start {mps.connected_clients()}")
        for mode in ("event", "no_event"):
            out = os.path.join(work, f"{mode}.txt")
            port = 29500 + random.randint(100, 900)
            before = mps.connected_clients()
            procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "--rank", str(r), "--procs", str(args.procs),
                                       "--iters", str(args.iters), "--port", str(port), "--out", out]
                                      + (["--no_event"] if mode == "no_event" else []),
                                      env=mps.client_env(), start_new_session=True,
                                      stdout=open(os.path.join(work, f"{mode}_w{r}.log"), "w"), stderr=subprocess.STDOUT)
                     for r in range(args.procs)]
            try:
                for pr in procs:
                    pr.wait(timeout=600)
            finally:
                for pr in procs:
                    if pr.poll() is None:
                        os.killpg(pr.pid, signal.SIGKILL)
            if not os.path.exists(out):
                print(f"{mode}: failed (logs {work})"); passed = False; continue
            res = ast.literal_eval(open(out).read())
            bad = sum(b + q for _, b, q in res)
            print(f"{mode}: [(rank, learner rollout mismatches, collector param mismatches)] = {res} | MPS connections {mps.connected_clients() - before}")
            passed &= (bad == 0) if mode == "event" else (bad > 0)
        print(f"MPS server pids {mps.server_pids()}")
    left = subprocess.run(["pgrep", "-u", str(os.getuid()), "-x", "nvidia-cuda-mps-control"], capture_output=True, text=True).stdout.split()
    print(f"daemons left after MPS stop: {left}")
    print("PASS" if passed else "FAIL")


if args.rank is None:
    launch()
else:
    worker()

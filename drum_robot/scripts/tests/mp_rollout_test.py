"""
[검증] Single GPU + Multi Process 2단계: launcher + Isaac Sim worker K 개 + 공유 rollout 메모리 (SharedMemory)

worker r: DrumRobotEnv (N env, CUDA Graph 켬), 무작위 행동으로 rollout (64 스텝) 을 --rollouts 번
  매 스텝 관측·보상·종료를 SharedMemory 자기 구간에 기록 + 같은 값을 로컬에도 보관
  rollout 끝: 로컬 기록의 비트 지문 (float 비트를 정수로 본 가중합, 순서 무관·정확) -> 공유 지문 칸 -> 내 이벤트 -> barrier
  rank 0: 모든 rank 이벤트 대기 -> 공유 버퍼 각 구간의 지문 = 그 rank 가 보낸 지문인지 -> 이벤트 -> barrier
  다음 rollout 은 rank 0 이벤트를 기다린 뒤 기록 (덮어쓰기 방지)
--kill_rank r --kill_at k: rank r 이 rollout k 뒤에 스스로 SIGKILL -> launcher 가 나머지 worker·MPS 를 정리하는지

실행 (레포 루트, 가상환경 켜고)
  python drum_robot/scripts/tests/mp_rollout_test.py --procs 2 --envs 1024 --gpu 1
  python drum_robot/scripts/tests/mp_rollout_test.py --procs 2 --envs 1024 --gpu 1 --kill_rank 1 --kill_at 1
"""

import argparse
import os
import sys
import tempfile

p = argparse.ArgumentParser()
p.add_argument("--procs", type=int, default=2)
p.add_argument("--envs", type=int, default=1024)
p.add_argument("--gpu", type=int, default=1)
p.add_argument("--no_mps", action="store_true")
p.add_argument("--rollouts", type=int, default=3)
p.add_argument("--kill_rank", type=int, default=-1)
p.add_argument("--kill_at", type=int, default=-1)
p.add_argument("--mp_rank", type=int, default=None)
args, _ = p.parse_known_args()

if args.mp_rank is None:
    # ---------------- launcher ----------------
    import subprocess
    from drum_robot.multiproc.launcher import MultiProcCfg, ProcessLauncher, python_worker
    work = tempfile.mkdtemp(prefix="mp_rollout_test_")
    cfg = MultiProcCfg(num_procs=args.procs, envs_per_proc=args.envs, gpu=args.gpu, mps=not args.no_mps)
    extra = ["--rollouts", str(args.rollouts), "--kill_rank", str(args.kill_rank), "--kill_at", str(args.kill_at), "--headless"]
    code = ProcessLauncher(cfg, python_worker(os.path.abspath(__file__), extra), work).run()
    res = os.path.join(work, "result.txt")
    print(open(res).read() if os.path.exists(res) else "(no result)")
    left = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", f"mp_rank.*{work}"], capture_output=True, text=True).stdout.split()
    mps_left = subprocess.run(["pgrep", "-u", str(os.getuid()), "-x", "nvidia-cuda-mps-control"], capture_output=True, text=True).stdout.split()
    print(f"launcher exit code {code} | workers left {left} | MPS daemons left {mps_left}")
    sys.exit(0)

# ---------------- worker ----------------
from isaaclab.app import AppLauncher
from drum_robot.multiproc.launcher import WorkerArgs
wp = argparse.ArgumentParser()
WorkerArgs.add_args(wp)
wp.add_argument("--rollouts", type=int); wp.add_argument("--kill_rank", type=int); wp.add_argument("--kill_at", type=int)
AppLauncher.add_app_launcher_args(wp)
wa = wp.parse_args()
app = AppLauncher(wa).app

import signal
import torch
from drum_robot.multiproc.control_channel import ControlChannel
from drum_robot.multiproc.process_events import ProcessEvents
from drum_robot.multiproc.shared_memory import SharedMemory
from drum_robot.multiproc.shared_tensors import SharedTensors
from drum_robot.tasks.drumrobot.drumrobot_cfg import DrumRobotEnvCfg
from drum_robot.tasks.drumrobot.drumrobot_env import DrumRobotEnv

def main():
    w = WorkerArgs(wa)
    K, r, N, T = w.num_procs, w.rank, w.envs_per_proc, 64
    cfg = DrumRobotEnvCfg(); cfg.scene.num_envs = N; cfg.seed = 42 + r
    env = DrumRobotEnv(cfg)
    obs = env.reset()[0]["policy"]
    dev = env.device
    w.mark_ready()

    ch = ControlChannel(r, K, w.port)
    mem = SharedMemory(T, ch, N, dev)
    mem.create_tensor("states", obs.shape[1])
    mem.create_tensor("rewards", 1)
    mem.create_tensor("terminated", 1, dtype=torch.bool)
    digests = SharedTensors(ch, {"d": ((K, 3), torch.int64)}, dev)["d"]          # rank 별 지문 [states, rewards, terminated]
    ev = ProcessEvents(ch, dev)
    g = torch.Generator(device=dev).manual_seed(7 + r)
    W = None


    def digest(x: torch.Tensor) -> torch.Tensor:
        # 비트 지문: 값의 비트를 정수로 보고 위치 가중 합 (정수 연산이라 합하는 순서와 무관, 비트가 하나라도 다르면 대개 달라짐)
        x = x.contiguous()
        b = x.view(torch.int32).to(torch.int64) if x.dtype == torch.float32 else x.to(torch.int64)
        wgt = torch.arange(b.numel(), device=b.device, dtype=torch.int64).view(b.shape) % 1000003 + 1
        return (b * wgt).sum()


    bad = torch.zeros((), device=dev, dtype=torch.long)
    for k in range(wa.rollouts):
        if k > 0:
            ev.wait(0)                                                   # rank 0 이 직전 rollout 을 다 읽음
        loc = {"states": [], "rewards": [], "terminated": []}
        for t in range(T):
            a = torch.rand((N, cfg.action_space), device=dev, generator=g) * 2 - 1
            nxt, rew, term, trunc, _ = env.step(a)
            sample = {"states": obs, "rewards": rew[:, None], "terminated": term[:, None]}
            mem.add_samples(**sample)
            for n, v in sample.items():
                loc[n].append(v.clone())
            obs = nxt["policy"]
        for i, n in enumerate(("states", "rewards", "terminated")):
            digests[r, i] = digest(torch.stack(loc[n]))
        ev.signal()
        ch.barrier()
        if r == 0:
            ev.wait_all()
            for q in range(K):
                sl = slice(q * N, (q + 1) * N)
                for i, n in enumerate(("states", "rewards", "terminated")):
                    bad += (digest(mem.get_tensor_by_name(n)[:, sl]) != digests[q, i]).long()
            ev.signal()
        ch.barrier()
        if r == wa.kill_rank and k == wa.kill_at:
            os.kill(os.getpid(), signal.SIGKILL)

    if r == 0:
        open(os.path.join(w.dir, "result.txt"), "w").write(
            f"{K}x{N}, {wa.rollouts} rollouts: per-rank slice digest mismatches {int(bad)} / {wa.rollouts * K * 3} checks "
            f"(last digests seen by rank 0 {digests.tolist()})")
    ch.barrier()
    ch.close()


WorkerArgs.run(main)

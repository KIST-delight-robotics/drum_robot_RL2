"""
Single GPU + Multi Process PPO 학습: 프로세스 K 개가 각자 Isaac Sim (env N 개, CUDA Graph) 으로 수집하고 하나의 PPO 를 학습
(train.py 는 그대로 단일 프로세스용. 구조는 drum_robot/multiproc/__init__.py, shared_ppo.py)

  launcher (이 스크립트를 --mp_rank 없이): MPS 데몬 + worker K 개 실행·감시 (drum_robot/multiproc/launcher.py)
  worker r: env N 개 (seed + r), SharedPPO. rank 0 이 업데이트·로그·체크포인트
  전체 env = K·N, rollout 메모리 = (rollouts, K·N) -> PPO 업데이트는 단일 프로세스 K·N env 와 같은 배치

실행 (레포 루트, 가상환경 켜고)
  python drum_robot/scripts/reinforcement_learning/skrl/train_mp.py --task DrumRobot-drum_robot-Direct-v0 --procs 2 --envs 2048 --gpu 1
  옵션: --max_iterations (기본 = agent yaml trainer.timesteps / rollouts), --progress_interval, --seed, --checkpoint (rank 0 이 읽어 모든 rank 로), --no_mps, hydra 설정 덮어쓰기
"""

import argparse
import os
import sys

parser = argparse.ArgumentParser(description="Single GPU + Multi Process PPO (skrl)")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--procs", type=int, default=2, help="number of processes K")
parser.add_argument("--envs", type=int, default=2048, help="envs per process N (total envs = K * N)")
parser.add_argument("--gpu", type=int, default=0, help="GPU shared by all processes (nvidia-smi index)")
parser.add_argument("--no_mps", action="store_true", help="no MPS daemon (kernels time-slice between processes)")
parser.add_argument("--seed", type=int, default=None, help="seed of rank r = seed + r")
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--progress_interval", type=float, default=600.0,
                    help="seconds between kept progress lines (a terminal also gets a live line every 2 s)")
args_cli, _ = parser.parse_known_args()

if "--mp_rank" not in sys.argv:                  # worker 는 launcher 가 --mp_rank 등을 붙여 실행
    # ---------------- launcher (Isaac Sim 없음) ----------------
    import tempfile
    from datetime import datetime

    from drum_robot.multiproc.launcher import MultiProcCfg, ProcessLauncher, python_worker

    cfg = MultiProcCfg(num_procs=args_cli.procs, envs_per_proc=args_cli.envs, gpu=args_cli.gpu, mps=not args_cli.no_mps,
                        progress_interval_s=args_cli.progress_interval)
    work = tempfile.mkdtemp(prefix=f"train_mp_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_")
    print(f"[train_mp] {cfg.num_procs} processes x {cfg.envs_per_proc} envs = {cfg.num_procs * cfg.envs_per_proc} envs total | GPU {cfg.gpu} | "
          f"MPS {'on' if cfg.mps else 'off'} | worker logs {work}")
    sys.exit(ProcessLauncher(cfg, python_worker(os.path.abspath(__file__), [*sys.argv[1:], "--headless"]), work).run())

# ---------------- worker ----------------
from isaaclab.app import AppLauncher

from drum_robot.multiproc.launcher import WorkerArgs

WorkerArgs.add_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import time
from datetime import datetime

import gymnasium as gym
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config

import drum_robot  # noqa: F401  gym.register
from drum_robot.multiproc.control_channel import ControlChannel
from drum_robot.multiproc.progress import ProgressFile
from drum_robot.multiproc.shared_runner import SharedRunner


@hydra_task_config(args_cli.task, "skrl_cfg_entry_point")
def main(env_cfg, agent_cfg: dict):
    w = WorkerArgs(args_cli)
    learner = w.rank == 0
    env_cfg.scene.num_envs = w.envs_per_proc
    env_cfg.sim.device = "cuda:0"                       # launcher 가 CUDA_VISIBLE_DEVICES 로 GPU 하나만 보이게 함
    if args_cli.max_iterations:
        agent_cfg["trainer"]["timesteps"] = args_cli.max_iterations * agent_cfg["agent"]["rollouts"]
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["trainer"]["disable_progressbar"] = not learner
    seed = args_cli.seed if args_cli.seed is not None else agent_cfg["seed"]
    agent_cfg["seed"] = seed + w.rank
    env_cfg.seed = seed + w.rank

    exp = agent_cfg["agent"]["experiment"]
    if learner:
        root = os.path.abspath(os.path.join("logs", "skrl", exp["directory"]))
        name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_ppo_torch_mp{w.num_procs}x{w.envs_per_proc}"
        if exp["experiment_name"]:
            name += f"_{exp['experiment_name']}"
        exp["directory"], exp["experiment_name"] = root, name
        log_dir = os.path.join(root, name)
        print(f"[INFO] Logging experiment in directory: {log_dir}")
        agent_cfg["multiproc"] = {"num_procs": w.num_procs, "envs_per_proc": w.envs_per_proc, "seed_per_rank": "seed + rank"}
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
        del agent_cfg["multiproc"]
        env_cfg.log_dir = log_dir
    else:
        exp["write_interval"] = 0
        exp["checkpoint_interval"] = 0

    env = SkrlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), ml_framework="torch")
    w.mark_ready()

    channel = ControlChannel(w.rank, w.num_procs, w.port)
    runner = SharedRunner(env, agent_cfg, channel, ProgressFile(w.dir))
    if learner and args_cli.checkpoint:
        path = retrieve_file_path(args_cli.checkpoint)
        print(f"[INFO] Loading model checkpoint from: {path}")
        runner.agent.load(path)
    start = time.time()
    runner.run()
    if learner:
        print(f"Training time: {time.time() - start:.1f} seconds")
    channel.barrier()
    channel.close()


WorkerArgs(args_cli).run(main)

"""
[검증] 접촉 센서 그룹 읽기 (env/contact.py ContactForceGroup) = 센서별 PhysX view 읽기

물리 스텝마다 scene.update 뒤에: 각 센서 force_matrix_w_history[:, 0] (그룹 view 에서 온 값) 를
그 센서 자신의 PhysX view (Isaac Lab 이 만든 센서별 view, 이전 방식) 로 같은 dt 로 다시 읽은 값과 비트 단위 비교
history 굴림도 확인: 이번 [:, 1:] = 직전 물리 스텝의 [:, :-1]
무작위 행동 (부드럽게), 리셋이 일어나도록 에피소드 2 초

실행 (레포 루트, 가상환경 켜고): python drum_robot/scripts/tests/contact_group_test.py --headless
옵션: --num_envs 256 --steps 300
"""

import argparse

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--steps", type=int, default=300)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import torch

from drum_robot.tasks.drumrobot.drumrobot_cfg import DrumRobotEnvCfg
from drum_robot.tasks.drumrobot.drumrobot_env import DrumRobotEnv

cfg = DrumRobotEnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.episode_length_s = 2.0
env = DrumRobotEnv(cfg)
env.reset()
sensors = [env.contact_L, env.contact_R, *env.self_contacts]
stats = {"physics_steps": 0, "value_mismatch": 0, "roll_mismatch": 0, "nonzero": 0}
prev = None

scene_update = env.scene.update


def checked_update(dt):
    global prev
    scene_update(dt)
    hs = [s.data.force_matrix_w_history for s in sensors]
    for s, h in zip(sensors, hs):
        own = s.contact_physx_view.get_contact_force_matrix(dt=s._sim_physics_dt).view(h[:, 0].shape)
        stats["value_mismatch"] += int(not torch.equal(h[:, 0], own))
        stats["nonzero"] += int((own != 0).sum())
    if prev is not None:
        for h, q in zip(hs, prev):
            stats["roll_mismatch"] += int(not torch.equal(h[:, 1:], q[:, :-1]))
    prev = [h.clone() for h in hs]
    stats["physics_steps"] += 1


env.scene.update = checked_update
g = torch.Generator(device=env.device).manual_seed(7)
a = torch.zeros(env.num_envs, cfg.action_space, device=env.device)
for _ in range(args.steps):
    a = 0.8 * a + 0.2 * (2 * torch.rand(a.shape, device=env.device, generator=g) - 1) * 3
    env.step(a.clamp(-1, 1))
    prev = None          # 리셋된 env 는 history 가 0 이 됨 -> 굴림 비교는 한 정책 스텝 안의 물리 스텝끼리만

ok = stats["value_mismatch"] == 0 and stats["roll_mismatch"] == 0 and stats["nonzero"] > 0
print(f"sensors {len(sensors)}, physics steps {stats['physics_steps']}: value mismatches {stats['value_mismatch']}, "
      f"history roll mismatches {stats['roll_mismatch']}, nonzero force entries {stats['nonzero']} -> {'PASS' if ok else 'FAIL'}", flush=True)
env.close()
app.close()

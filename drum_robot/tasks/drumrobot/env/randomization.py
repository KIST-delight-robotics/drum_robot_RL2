"""
도메인 랜덤화: 실기에서는 저절로 일어나는 일을 학습 때 흉내 냄 (배포 코드와 무관, 실기 측정에 맞춰 조정하는 값)

DelayRandomizer   명령 지연 [물리 스텝] 을 env별로 뽑아 ControlDelay 에 넣음 (시작할 때, 리셋마다). 지연 동작 자체는 motor.py
JointDisturbance  외란 토크 (마찰·케이블·모델 오차 대신), 물리 스텝마다
DrumRandomizer    드럼 반발계수·마찰계수 (시작할 때 한 번), 드럼 위치 노이즈 (에피소드마다). 지금 드럼 위치 = .pos
SensorNoise       관절 위치·속도 측정 잡음 (관측에만, 보상은 실제 값), 관측마다
(드럼별 범위·노이즈 크기는 드럼 데이터라 specs.py Instruments 에 있음)
"""

from __future__ import annotations

import torch                                                    # pyright: ignore[reportMissingImports]

from isaaclab.assets import Articulation, RigidObjectCollection # pyright: ignore[reportMissingImports]
from isaaclab.utils import configclass                          # pyright: ignore[reportMissingImports]

from ..specs import Instruments
from .motor import ControlDelay


@configclass
class RandomizationCfg:
    # 명령 지연 [물리 스텝], env마다 [min, max]에서 뽑음. max = 0이면 끔, min = max 면 고정 지연
    delay_steps_min: int = 1
    delay_steps_max: int = 1
    # 외란 토크 (평균 0 가우시안), waist_dist_std = 0이면 전부 끔
    waist_dist_std: float = 0.2         # [N m] 허리
    arm_dist_std: float = 0.05          # [N m] 어깨 yaw·pitch·팔꿈치
    wrist_dist_std: float = 0.01        # [N m] 손목
    dist_hold_s: float = 0.5            # [s] 평균 몇 초마다 새로 뽑을지 (env·관절마다 따로)
    # 측정 잡음 (가우시안 표준편차, 관측에만 적용, 보상은 실제 값). 0이면 끔
    pos_noise_std: float = 1.5e-4       # [rad] TMotor 위치 (pos_noise_std = 0 이면 손목 위치 잡음도 끔)
    wrist_pos_noise_std: float = 6e-5   # [rad] 손목(Maxon) 위치 (실기 정지 잡음 6e-5 / 4e-5 이하). 손목 속도는 이 위치의 차분이라 따로 안 넣음
    vel_noise_std: float = 0.06         # [rad/s] TMotor 속도
    # 드럼 위치 노이즈 (리셋마다, 가우시안 표준편차). 0이면 끔
    drum_noise_scale: float = 0.02      # [m]


class DelayRandomizer:
    # env별 명령 지연을 [min, max] 에서 뽑아 ControlDelay 에 넣음: 만들 때 전체, 리셋마다 그 env (max = 0 이면 리셋 때 안 뽑음)
    def __init__(self, cfg: RandomizationCfg, delay: ControlDelay, num_envs: int, device):
        self.cfg, self.delay, self.device = cfg, delay, device
        delay.set_delay(slice(None), self._sample(num_envs))

    def reset(self, env_ids: torch.Tensor):
        if self.cfg.delay_steps_max > 0:
            self.delay.set_delay(env_ids, self._sample(len(env_ids)))

    def _sample(self, n: int) -> torch.Tensor:
        return torch.randint(self.cfg.delay_steps_min, self.cfg.delay_steps_max + 1, (n,), device=self.device)   # (n,) [물리 스텝]


class JointDisturbance:
    # 외란 토크: 허리 1, 팔 6 (어깨 yaw·pitch·팔꿈치), 손목 2. 물리 스텝마다 확률적으로 새로 뽑아 hold_s 정도 유지
    def __init__(self, cfg: RandomizationCfg, num_envs: int, waist_id: int, arm_ids: list[int], wrist_ids: list[int], device):
        self.cfg = cfg
        self.waist_ids, self.arm_ids, self.wrist_ids = (torch.tensor(i, device=device) for i in ([waist_id], arm_ids, wrist_ids))   # articulation 관절 번호, # GPU 인덱스 (list 로 인덱싱하면 호출마다 CPU->GPU 복사 = 동기화)
        self.waist = torch.zeros((num_envs, 1), device=device)            # 지금 걸린 외란 [N m]
        self.arm = torch.zeros((num_envs, 6), device=device)
        self.wrist = torch.zeros((num_envs, 2), device=device)            # [왼, 오른]

    def apply(self, robot: Articulation, physics_dt: float):
        # 제자리 갱신 (버퍼 주소 고정: 행동 CUDA Graph 안에서 불림)
        c = self.cfg
        if c.waist_dist_std <= 0:
            return
        N, dev = self.waist.shape[0], self.waist.device
        p = physics_dt / c.dist_hold_s                              # 물리 스텝마다 다시 뽑을 확률
        renew = torch.rand(N, 1, device=dev) < p
        torch.where(renew, c.waist_dist_std * torch.randn_like(self.waist), self.waist, out=self.waist)
        robot.set_joint_effort_target(self.waist, joint_ids=self.waist_ids)
        renew_arm = torch.rand(N, 6, device=dev) < p                      # 관절마다 따로 다시 뽑음
        torch.where(renew_arm, c.arm_dist_std * torch.randn_like(self.arm), self.arm, out=self.arm)
        robot.set_joint_effort_target(self.arm, joint_ids=self.arm_ids)
        renew_wrist = torch.rand(N, 2, device=dev) < p
        torch.where(renew_wrist, c.wrist_dist_std * torch.randn_like(self.wrist), self.wrist, out=self.wrist)
        robot.set_joint_effort_target(self.wrist, joint_ids=self.wrist_ids)

    def reset(self, env_ids: torch.Tensor):
        dev = self.waist.device
        self.waist[env_ids] = self.cfg.waist_dist_std * torch.randn(len(env_ids), 1, device=dev)
        self.arm[env_ids] = self.cfg.arm_dist_std * torch.randn(len(env_ids), 6, device=dev)
        self.wrist[env_ids] = self.cfg.wrist_dist_std * torch.randn(len(env_ids), 2, device=dev)


class SensorNoise:
    # 관절 위치·속도 측정 잡음 (제어 관절 순서 (N, 9)). 양자화 전에 더함 (실기: 잡음 낀 실제 값을 엔코더가 읽음)
    def __init__(self, cfg: RandomizationCfg, tmotor_mask: torch.Tensor, wrist_ids: list[int], num_envs: int):
        self.num_wrist = len(wrist_ids)
        self.cfg = cfg
        self.tmotor_mask = tmotor_mask                  # (1, 9) TMotor 관절
        self.wrist_ids = torch.tensor(wrist_ids, device=tmotor_mask.device)   # 손목 (Maxon) 관절, # GPU 인덱스 (list 로 인덱싱하면 호출마다 CPU->GPU 복사 = 동기화)
        self.num_envs = num_envs

    def apply(self, joint_pos: torch.Tensor, joint_vel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        if c.pos_noise_std > 0:
            noise = c.pos_noise_std * torch.randn_like(joint_pos) * self.tmotor_mask                          # TMotor 관절 전부
            noise[:, self.wrist_ids] = c.wrist_pos_noise_std * torch.randn(self.num_envs, self.num_wrist, device=joint_pos.device)   # 손목 (Maxon)
            joint_pos = joint_pos + noise
        if c.vel_noise_std > 0:
            noise = c.vel_noise_std * torch.randn_like(joint_vel) * self.tmotor_mask                          # TMotor 관절 전부
            joint_vel = joint_vel + noise
        return joint_pos, joint_vel


class DrumRandomizer:
    # 드럼 재질 (만들 때 한 번, 드럼별 범위는 Instruments) + 드럼 위치 노이즈 (리셋마다, cfg.drum_noise_scale)
    def __init__(self, cfg: RandomizationCfg, drums: RigidObjectCollection, instruments: Instruments, hit_points: dict, num_envs: int, z_offset: float, device):
        insts = list(instruments.all.values())
        self.drums = drums
        self.noise_scale = cfg.drum_noise_scale
        self.z_offset = z_offset                                                 # 드럼 높이 보정 (로봇 허리 관절 높이) [m]
        self.half_thickness = torch.tensor([inst.thickness / 2 for inst in insts], device=device, dtype=torch.float32)   # (M,)
        e, mu = self._randomize_material(drums, insts, num_envs)                 # 반발계수·마찰 랜덤화: 시작할 때 한 번
        self.restitution = e.to(device)                                          # (N, M) 로그/critic 용 (actor 관측에는 넣지 않음)
        self.friction = mu.to(device)
        self.default_pos = torch.tensor([inst.position for inst in insts], device=device, dtype=torch.float32)   # (M, 3) 윗면 중심
        self.pos = torch.zeros((num_envs, len(insts), 3), device=device, dtype=torch.float32)   # 지금 드럼 윗면 중심 (env 좌표), 리셋마다 노이즈
        hit_xy = torch.tensor([[hit_points[n][2][:2] for n in instruments.all], [hit_points[n][0][:2] for n in instruments.all]], device=device, dtype=torch.float32)   # (2, M, 2) 손별 타격점 xy [왼손, 오른손] (실기 json)
        self.hit_offset = hit_xy - self.default_pos[:, :2]                       # (2, M, 2) 드럼 중심 -> 손별 타격점
        self.hit_pos = torch.zeros((num_envs, 2, len(insts), 3), device=device, dtype=torch.float32)   # 지금 손별 타격점 (env 좌표), z = 드럼 윗면

    def reset(self, env_ids: torch.Tensor, env_origins: torch.Tensor):
        # 드럼 위치 = 기본 위치 + 노이즈 -> self.pos, 시뮬레이션에 씀
        drum_pos = self.default_pos.unsqueeze(0).repeat(len(env_ids), 1, 1)    # (M, 3) -> (n, M, 3)
        drum_pos = drum_pos + self.noise_scale * torch.randn_like(drum_pos)
        drum_pos[:, :, 2] = drum_pos[:, :, 2] + self.z_offset

        pose = torch.zeros((len(env_ids), drum_pos.shape[1], 7), device=drum_pos.device, dtype=torch.float32)
        pose[..., :3] = drum_pos + env_origins[env_ids].unsqueeze(1)            # env 좌표 -> 월드 좌표
        pose[..., 2] -= self.half_thickness                                     # 윗면 -> 원판 중심
        pose[..., 3] = 1.0                                                      # 회전 없음 (w, x, y, z)
        self.drums.write_object_pose_to_sim(pose, env_ids=env_ids)
        self.pos[env_ids] = drum_pos
        self.hit_pos[env_ids] = drum_pos[:, None]
        self.hit_pos[env_ids, :, :, :2] += self.hit_offset

    @staticmethod
    def _randomize_material(drums: RigidObjectCollection, insts: list, num_envs: int) -> tuple[torch.Tensor, torch.Tensor]:
        # 환경마다, 드럼마다 반발계수와 마찰계수를 범위 안에서 랜덤으로 정해 PhysX 에 씀 (CPU)
        # Isaac Lab 기본 randomize_rigid_body_material은 RigidObjectCollection 미지원이라 직접 구현
        # 반환: 반발계수, 마찰계수 (N, M) CPU
        view = drums.root_physx_view
        N, M = num_envs, drums.num_objects

        def sample(ranges: list) -> torch.Tensor:
            # 드럼별 (하한, 상한) -> (N, M) 랜덤 값, 0.01 단위 (서로 다른 재질 수 제한, PhysX 약 64000개 한도)
            lo = torch.tensor([r[0] for r in ranges])   # (M,) CPU
            hi = torch.tensor([r[1] for r in ranges])
            return torch.round((lo + (hi - lo) * torch.rand(N, M)) * 100) / 100

        e = sample([inst.restitution_range for inst in insts])     # (N, M) 반발계수
        mu = sample([inst.friction_range for inst in insts])       # (N, M) 마찰계수 (정지·운동 같은 값)

        # 재질 값 = [정지마찰, 동마찰, 반발], view 순서는 드럼 우선 (드럼번호 * N + env번호)
        mats = view.get_material_properties().reshape(M, N, -1, 3)    # CPU 텐서
        mats[..., 0] = mu.T.unsqueeze(-1)
        mats[..., 1] = mu.T.unsqueeze(-1)
        mats[..., 2] = e.T.unsqueeze(-1)
        view.set_material_properties(mats.reshape(M * N, -1, 3), torch.arange(M * N))
        return e, mu

from __future__ import annotations
                                                    # 실제 패키지 누락이 아니라 Isaac Sim이 런타임에서 import path를 추가하는 구조 때문
from isaaclab.envs import DirectRLEnvCfg            # pyright: ignore[reportMissingImports]
from isaaclab.scene import InteractiveSceneCfg      # pyright: ignore[reportMissingImports]
from isaaclab.sim import SimulationCfg, PhysxCfg    # pyright: ignore[reportMissingImports]
from isaaclab.utils import configclass              # pyright: ignore[reportMissingImports]
import isaaclab.sim as sim_utils                    # pyright: ignore[reportMissingImports]

from .components.score_matcher import ScoreMatcherCfg
from .components.stick_hit_detector import StickHitCfg
from .components.reward import RewardCfg
from .components.robot_initializer import RobotInitializerCfg
from .components.alignment_command import AlignmentCommandCfg
from .components.robotic_drum_score import RDSCfg
from .components.sticking_planner import StickingPlannerCfg
from .env.action import ActionCfg
from .env.motor import RobotMotorsCfg
from .env.observation import ObservationCfg
from .env.randomization import RandomizationCfg
from .env.scene import DrumSceneCfg
from .env.step_graph import StepGraphCfg
from .env.visualizer import VisualizerCfg

# sim
SIM_DT = 0.005     # 5ms x decimation 3 = 정책 15ms (66.7Hz)
DEVICE = "cuda"

@configclass
class DrumRobotEnvCfg(DirectRLEnvCfg):

    """ 기본 환경 설정 """
    decimation: int = 3             # 정책(Policy) 업데이트 한 번당 시뮬레이션 스텝 수
    episode_length_s: float = 5.0   # 에피소드 최대 길이 (초)
    action_space: int = 9           # 로봇 제어 차원
    observation_space: int = 114   # 관측 차원 (+ 목표 어깨 yaw 속도 θ̇1_d, θ̇2_d 2)
    state_space: int = 0

    # 단계별 설정 (정의는 각 처리 파일 옆, 여기서 조립 -> 런의 params/env.yaml 에 기록되고 명령줄로 덮어쓸 수 있음)
    drum_scene: DrumSceneCfg = DrumSceneCfg()               # 로봇·드럼·접촉 센서 (env/scene.py)
    action: ActionCfg = ActionCfg()                         # 행동 -> 누적 관절 목표 (env/action.py, 실기 호스트와 같은 식)
    motors: RobotMotorsCfg = RobotMotorsCfg()               # 실기 모터 9개: 종류·방향·0점, 종류별 해상도 (env/motor.py)
    randomization: RandomizationCfg = RandomizationCfg()    # 도메인 랜덤화: 명령 지연, 외란 토크, 측정 잡음 (env/randomization.py)
    observation: ObservationCfg = ObservationCfg()          # 관측 정규화 (env/observation.py)
    stick_hit: StickHitCfg = StickHitCfg()                  # 스틱 타격 판정 (components/stick_hit_detector.py)
    score_matcher: ScoreMatcherCfg = ScoreMatcherCfg()      # 악보 채점 (components/score_matcher.py)
    rds: RDSCfg = RDSCfg()                                  # 악보 (components/robotic_drum_score.py)
    planner: StickingPlannerCfg = StickingPlannerCfg()      # 손 배정 (components/sticking_planner.py)
    alignment: AlignmentCommandCfg = AlignmentCommandCfg()  # 정렬 목표 (components/alignment_command.py)
    reward: RewardCfg = RewardCfg()                         # 보상 (components/reward.py)
    robot_initializer: RobotInitializerCfg = RobotInitializerCfg()   # 시작 자세 (components/robot_initializer.py)
    visualizer: VisualizerCfg = VisualizerCfg()             # 화면 표시 (env/visualizer.py, 학습 기본 꺼짐)
    cuda_graph: StepGraphCfg = StepGraphCfg()               # 행동·물리 스텝·보상·관측 계산 CUDA Graph (env/step_graph.py, 기본 켜짐)

    # Simulation
    sim: SimulationCfg = SimulationCfg(
        dt=SIM_DT,
        device=DEVICE,
        render_interval=decimation,
        physx=PhysxCfg(
            bounce_threshold_velocity=0.1,  # 기본 0.5m/s 이하 충돌은 반발 무시 → 낮춤
            # PhysX GPU 버퍼 용량: Isaac Lab 기본값은 이 장면에 수십~수백 배 커서 프로세스당 VRAM ~1.9 GB 낭비 (다중 프로세스 학습의 걸림돌)
            # 4096 env, 무작위 행동·리셋 400 스텝에서 PhysX 가 보고한 최대 필요량의 16~35배로 줄임 (물리 결과 비트 단위 동일 확인)
            # 넘치면 PhysX 가 로그에 overflow 경고를 냄 -> env 를 크게 늘리거나 접촉이 많은 장면으로 바꾸면 다시 잴 것
            gpu_found_lost_aggregate_pairs_capacity=2**20,  # 최대 필요 57,344  (기본 2**25)
            gpu_found_lost_pairs_capacity=2**20,            # 최대 필요 36,864  (기본 2**21)
            gpu_total_aggregate_pairs_capacity=2**19,       # 최대 필요 31,434  (기본 2**21)
            gpu_max_rigid_contact_count=2**18,              # 최대 필요 7,473   (기본 2**23)
            gpu_temp_buffer_capacity=2**21,                 # 최대 필요 123,508 (기본 2**24)
        ),
        # 장면 기본 재질: 재질이 없는 스틱 캡슐·로봇 링크가 사용
        physics_material=sim_utils.RigidBodyMaterialCfg(
            restitution=0.0,
            restitution_combine_mode="max",     # max(드럼 e, 0) = 드럼 e
            # 마찰
            static_friction=2.0,
            dynamic_friction=2.0,
            friction_combine_mode="min",
        ),
    )

    # Scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=128, env_spacing=2.0, replicate_physics=True)

    def __post_init__(self):
        # 접촉 센서는 정책 스텝 안의 물리 스텝을 모두 기록
        s = self.drum_scene
        for c in (s.contact_L, s.contact_R, s.self_contact):
            c.history_length = self.decimation

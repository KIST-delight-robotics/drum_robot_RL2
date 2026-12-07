"""
장면 구성: 로봇, 드럼, 접촉 센서 (DrumSceneCfg 설정 -> DrumScene 이 만들어 Isaac Lab scene 에 등록)
(드럼 재질 랜덤화·위치 노이즈는 randomization.py)
"""

from __future__ import annotations

import os

import torch                                                    # pyright: ignore[reportMissingImports]

import isaaclab.sim as sim_utils                                # pyright: ignore[reportMissingImports]
from isaaclab.actuators import ImplicitActuatorCfg              # pyright: ignore[reportMissingImports]
from isaaclab.assets import Articulation, ArticulationCfg, RigidObjectCfg, RigidObjectCollection, RigidObjectCollectionCfg   # pyright: ignore[reportMissingImports]
from isaaclab.scene import InteractiveScene                     # pyright: ignore[reportMissingImports]
from isaaclab.sensors import ContactSensorCfg                   # pyright: ignore[reportMissingImports]
from isaaclab.sim import GroundPlaneCfg, spawn_ground_plane     # pyright: ignore[reportMissingImports]
from isaaclab.utils import configclass                          # pyright: ignore[reportMissingImports]

from ..specs import Instruments
from .contact import ContactForceGroup, DrumContactSensor

USD_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "..", "assets", "drum_robot", "usd", "drum_robot.usd")
ROBOT_PRIM = "/World/envs/env_.*/Robot"                         # env_.*를 써야 수백 개의 환경에 복제됩니다
LINK_PRIM = ROBOT_PRIM + "/drumrobot_RL_urdf"                   # 로봇 링크 prim 의 부모
DRUM_PATHS = [f"/World/envs/env_.*/Drum_{name}" for name in Instruments().all]   # 순서 = 드럼 인덱스


@configclass
class DrumSceneCfg:
    # 로봇 높이: env 좌표 z - robot_waist_joint_offset_z = IK·실기 좌표 z (허리 관절 원점)
    robot_waist_joint_to_link_z: float = 0.0755
    robot_waist_joint_offset_z: float = 1.0

    robot: ArticulationCfg = ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=USD_PATH,
            activate_contact_sensors=True,      # 로봇 강체에 PhysX 접촉 보고 켜기 (ContactSensor 필요)
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,       # 자기 충돌 켜기 (교차 타격 때 팔·손목·스틱끼리 부딪힘)
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=1,
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=10.0,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, robot_waist_joint_offset_z + robot_waist_joint_to_link_z),
            joint_pos={"(.*)": 0.0},
        ),
        prim_path=ROBOT_PRIM,
        actuators={
            "waist": ImplicitActuatorCfg(
                joint_names_expr=["waist_joint"],
                stiffness=80.0,         # 실기 MIT Kp
                damping=4.0,            # 실기 MIT Kd (상한 5)
                effort_limit_sim=36.0,      # AK10_9 peak torque 약 48 N m
                velocity_limit_sim=28.0,    # AK10_9 no-load 약 28 rad/s
                armature=0.01,
            ),
            "arm": ImplicitActuatorCfg(
                joint_names_expr=[
                    "right_shoulder_1", "left_shoulder_1",
                    "right_shoulder_2", "left_shoulder_2",
                    "right_elbow", "left_elbow",
                ],
                stiffness=80.0,         # 실기 MIT Kp
                damping=4.0,            # 실기 MIT Kd (상한 5)
                effort_limit_sim=18.0,      # AK70_10 peak torque 약 24.8 N m (current_limit 23.2A 와 정합)
                velocity_limit_sim=46.0,    # AK70_10 no-load 약 46 rad/s
                armature=0.01,
            ),
            "wrist": ImplicitActuatorCfg(
                joint_names_expr=["right_wrist", "left_wrist"],
                stiffness=1.4,          # 실기 CST kp(40) x gear(35) / 1000
                damping=0.14,           # 실기 CST kd(4) x gear(35) / 1000
                effort_limit_sim=2.5,       # GPX22HP 단속 허용토크 2.4 N m (기어헤드가 병목)
                velocity_limit_sim=30.0,
                armature=1.1e-3,
            ),
        },
    )

    @staticmethod
    def _drums_cfg(waist_z: float) -> RigidObjectCollectionCfg:
        # 드럼 헤드 강체 (고정). 드럼마다 반복하며 허리 높이를 써야 해서 메서드로 둠
        # (클래스 본문의 comprehension 은 클래스 변수를 못 읽고, for 문은 반복 변수가 cfg 항목으로 남음)
        objs = {}
        for name, inst in Instruments().all.items():
            x, y, z = inst.position
            objs[name] = RigidObjectCfg(
                prim_path=f"/World/envs/env_.*/Drum_{name}",
                spawn=sim_utils.CylinderCfg(
                    radius=inst.radius,
                    height=inst.thickness,
                    axis="Z",
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),                  # 맞아도 안 움직이는 고정 강체
                    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.05, rest_offset=0.0), # 5cm 전부터 접촉 감시 (빠른 타격 터널링 방지)
                    physics_material=sim_utils.RigidBodyMaterialCfg(
                        restitution=sum(inst.restitution_range) / 2,        # 임시값, DrumRandomizer 가 랜덤으로 덮어씀
                        static_friction=sum(inst.friction_range) / 2,       # 임시값, DrumRandomizer 가 랜덤으로 덮어씀
                        dynamic_friction=sum(inst.friction_range) / 2,
                        restitution_combine_mode="max",                     # 스틱과 접촉 시 드럼 값 사용
                    ),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.3, 0.3)),
                ),
                # 윗면이 타면 위치가 되도록 두께 절반만큼 내림
                init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, z + waist_z - inst.thickness / 2)),
            )
        return RigidObjectCollectionCfg(rigid_objects=objs)

    drums: RigidObjectCollectionCfg = _drums_cfg(robot_waist_joint_offset_z)
    del _drums_cfg      # 만들 때만 씀. 남겨 두면 configclass 가 설정 항목으로 등록해 hydra 덮어쓰기가 깨짐

    # 스틱(손목 링크) - 드럼 접촉 센서: 드럼별 접촉력(force_matrix)은 센서당 prim 1개일 때만 정확해서 좌/우 분리
    # history_length 는 DrumRobotEnvCfg.__post_init__ 이 decimation 으로 맞춤 (정책 스텝 안의 물리 스텝 모두 기록)
    contact_L: ContactSensorCfg = ContactSensorCfg(
        prim_path=LINK_PRIM + "/left_wrist",
        filter_prim_paths_expr=DRUM_PATHS,  # 드럼별 접촉력을 따로 받음
        history_length=3,
        track_contact_points=False,         # 실제 접촉 지점 (마지막 물리 스텝 것만). 학습은 안 씀, start_pose_view 가 켬 (켜면 Isaac Lab 갱신 경로라 느림)
        max_contact_data_count_per_prim=16, # 접촉 지점 버퍼 크기 (track_contact_points 일 때)
    )
    contact_R: ContactSensorCfg = contact_L.replace(prim_path=LINK_PRIM + "/right_wrist")

    # 자기 충돌 (몸통 포함, table_collision_check.py 와 같은 판정): 팔 부위 8개마다 센서 1개, 로봇 나머지 11부위와의 접촉력을 부위별로 받음
    #   바로 이어진 부위끼리는 USD 관절에서 충돌이 꺼져 있어 항상 0. 센서는 DrumScene 이 아래 틀의 prim_path, filter 만 바꿔 만듦
    #   손목 링크 = 손목 캡슐 + 스틱 캡슐 -> 스틱·손목끼리 접촉도 잡힘. 드럼 접촉용 contact_L/R 와 별개
    self_contact_body: tuple = ("base_link", "waist", "head", "head_2")                                   # 몸통 (충돌체 있음)
    self_contact_arm: tuple = ("left_shoulder_1", "left_shoulder_2", "left_elbow", "left_wrist",
                               "right_shoulder_1", "right_shoulder_2", "right_elbow", "right_wrist")    # 팔 부위 (센서 다는 곳)
    self_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path=LINK_PRIM + "/left_wrist",
        history_length=3,
    )


class DrumScene:
    # 로봇, 드럼, 접촉 센서를 만들어 Isaac Lab scene 에 등록 (등록한 센서는 물리 스텝마다 갱신, 리셋도 자동), env 복제, 바닥·조명
    # 시작할 때 한 번 (DirectRLEnv._setup_scene)
    def __init__(self, cfg: DrumSceneCfg, scene: InteractiveScene, device):
        self.robot = Articulation(cfg.robot)
        self.drums = RigidObjectCollection(cfg.drums)                       # 드럼 헤드 강체 (고정)
        self.contact_L = DrumContactSensor(cfg.contact_L)                       # 왼쪽 스틱 - 드럼 접촉
        self.contact_R = DrumContactSensor(cfg.contact_R)                       # 오른쪽 스틱 - 드럼 접촉

        # 자기 충돌 센서: 팔 부위 8개, 센서마다 상대 부위 11개
        root = LINK_PRIM
        arm, body = cfg.self_contact_arm, cfg.self_contact_body
        filt = [[b for b in body + arm if b != a] for a in arm]                 # 센서마다 받는 상대 부위 11개 (force_matrix 열 순서)
        self.self_contacts = [DrumContactSensor(cfg.self_contact.replace(prim_path=f"{root}/{a}", filter_prim_paths_expr=[f"{root}/{b}" for b in f]))
                              for a, f in zip(arm, filt)]
        # 같은 상대 수끼리 PhysX view 하나로 읽음 (env/contact.py): 드럼 (좌·우 손목 x 드럼), 자기 충돌 (팔 부위 8 x 상대 11)
        self.contact_groups = [ContactForceGroup([self.contact_L, self.contact_R]), ContactForceGroup(self.self_contacts)]
        self.self_kind = torch.tensor([[1 if b in body else (2 if b.split("_")[0] == a.split("_")[0] else 0) for b in f] for a, f in zip(arm, filt)],
                                      device=device)                            # (8, 11) 충돌 종류 0 왼팔–오른팔, 1 팔–몸통, 2 같은 팔

        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        scene.articulations["robot"] = self.robot
        scene.rigid_object_collections["drums"] = self.drums
        scene.sensors["contact_L"] = self.contact_L
        scene.sensors["contact_R"] = self.contact_R
        for i, sensor in enumerate(self.self_contacts):
            scene.sensors[f"self_contact_{i}"] = sensor
        scene.clone_environments(copy_from_source=False)

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

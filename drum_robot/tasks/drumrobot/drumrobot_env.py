from __future__ import annotations
                                                                # 실제 패키지 누락이 아니라 Isaac Sim이 런타임에서 import path를 추가하는 구조 때문
import functools
import torch                                                    # pyright: ignore[reportMissingImports]
from dataclasses import dataclass
from typing import Sequence

import numpy as np                                              # pyright: ignore[reportMissingImports]
import gymnasium as gym                                         # pyright: ignore[reportMissingImports]

from isaaclab.envs import DirectRLEnv                           # pyright: ignore[reportMissingImports]

from .drumrobot_cfg import DrumRobotEnvCfg
from .specs import Instruments, RobotSpec
from .env.robot_interface import RobotInterface
from .components.robotic_drum_score import RDS
from .components.stick_hit_detector import StickHitDetector
from .components.score_matcher import ScoreMatcher
from .components.reward import RewardComputer
from .components.alignment_command import AlignmentCommand
from .components.robot_initializer import RobotInitializer
from .components.note_assigner import NoteAssigner
from .env.visualizer import Visualizer
from .env.scene import DrumScene
from .env.motor import RobotMotors
from .env.action import JointTargetAction
from .env.randomization import DelayRandomizer, JointDisturbance, DrumRandomizer, SensorNoise
from .env.sensing import StickSensing
from .env.sim_inputs import SimInputs
from .env.step_graph import StepGraph
from .env.substep_record import SubstepRecord
from .env.observation import ObservationBuilder

from drum_robot.utils.logger import EnvLogger, LoggerCfg


@dataclass
class RewardStep:
    # _compute_rewards 결과 (GPU 계산만, CUDA Graph 출력). 로그 누적·텐서보드·화면 표시는 Graph 밖에서 이 값을 읽음
    reward: torch.Tensor                    # (N,)
    log: dict[str, torch.Tensor]            # 보상 항목별 (N, ...) -> EnvLogger
    log_mean: torch.Tensor                  # (len(log),) 항목별 전체 env 평균, log 와 같은 순서 -> extras["log"] (텐서보드)
    next_hits: torch.Tensor                 # (N, K, M+2) 다음 음표 (화면 표시)
    tip_pos: torch.Tensor                   # (N, 2, 3) 스틱 끝 (화면 표시)
    hit_per_arm: torch.Tensor               # (N, 2, M) 이번 스텝 타격 (화면 표시)


class DrumRobotEnv(DirectRLEnv):
    cfg: DrumRobotEnvCfg

    # ============================================================
    # Isaac Lab DirectRLEnv 가 부르는 칸 (시그니처 바꾸지 말 것). 계산은 env/, components/ 에 있고 여기서는 순서대로 부르기만 함
    # 초기화: _setup_scene -> __init__
    # 정책 스텝: _pre_physics_step -> (_apply_action -> 물리 스텝 -> 센서 갱신) x decimation -> _get_dones -> _get_rewards
    #            -> (끝난 env) _reset_idx -> _get_observations
    # ============================================================

    def __init__(self, cfg: DrumRobotEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        N = self.num_envs

        # Space 정의 (반드시 single-env shape로 정의)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(self.cfg.action_space,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.cfg.observation_space,), dtype=np.float32)

        self.episode_length_step = int(self.cfg.episode_length_s / self.step_dt)
        self.steps = torch.zeros((N,), device=self.device, dtype=torch.int64)
        self.steps_cpu = 0      # 위 steps 의 CPU 사본 (모든 env 가 같은 스텝에 시작·리셋 -> 값 하나). 리셋 시점을 GPU 동기화 없이 정함 (step)
        # NaN 기록 [보상, 관측]: 매 스텝 GPU 에서 누적만 하고 (동기화 없음) PPO 업데이트 전에 check_nan() 이 확인
        self.nan_seen = torch.zeros(2, device=self.device, dtype=torch.bool)

        # ---- 드럼 ----
        self.instruments = Instruments()
        M = len(self.instruments.all)
        self.drum_rand = DrumRandomizer(self.cfg.randomization, self.drums, self.instruments, self.cfg.robot_initializer.hit_points, N, self.cfg.drum_scene.robot_waist_joint_offset_z, self.device)   # 재질 (여기서 한 번), 위치 노이즈 (리셋마다)
        self.drum_pos = self.drum_rand.pos                                    # (N, M, 3) 지금 드럼 윗면 중심 (env 좌표), 리셋 때 내용만 덮어씀
        self.hit_pos = self.drum_rand.hit_pos                                 # (N, 2, M, 3) 지금 손별 타격점 [왼손, 오른손] (env 좌표), 리셋 때 내용만 덮어씀

        # ---- components ----
        score_cfg, rds_cfg = self.cfg.score_matcher, self.cfg.rds
        max_lookahead_step = int(rds_cfg.max_lookahead_s / self.step_dt)
        hit_window_step = round(score_cfg.max_match_window_s / self.step_dt)                 # 최대 매칭 범위 [스텝]
        self.robot_interface = RobotInterface(self.robot, self.device)                       # 관절 읽고 쓰기 (로봇 관절각)
        self.rds = RDS(rds_cfg, N, M, self.episode_length_step, max_lookahead_step, self.step_dt, hit_window_step, self.device)   # 악보
        self.stick_hit = StickHitDetector(self.cfg.stick_hit, N, M, self.cfg.decimation, self.step_dt,
                                          score_cfg.wrist_down_max_s, self.device)                   # 스틱 타격 판정 (물리)
        self.score_matcher = ScoreMatcher(score_cfg, N, M, self.episode_length_step, hit_window_step,
                                          self.step_dt, self.cfg.decimation, self.device)            # 악보 채점

        # ---- 행동 -> 관절 목표 ----
        ctrl_joint_names = self.robot_interface.ctrl_joint_names
        self.ctrl_joint_ids = self.robot_interface.ctrl_joint_ids                        # 제어 관절 9개 (articulation 번호)
        low, high = self.robot_interface.joint_low, self.robot_interface.joint_high
        max_lead = (self.robot.data.joint_effort_limits[0, self.ctrl_joint_ids]
                    / self.robot.data.joint_stiffness[0, self.ctrl_joint_ids]).unsqueeze(0)   # (1, 9) 토크 제한 / 강성
        self.action = JointTargetAction(self.cfg.action, ctrl_joint_names, N, max_lead, low, high, self.step_dt, self.device)
        rand_cfg = self.cfg.randomization
        self.motors = RobotMotors(self.cfg.motors, ctrl_joint_names, self.robot_interface.robot_spec.joint_name_to_ik_result_idx,
                                  N, rand_cfg.delay_steps_max, self.device)
        self.delay_rand = DelayRandomizer(rand_cfg, self.motors.delay, N, self.device)                   # env별 명령 지연
        self.wrist_ids = [i for i, n in enumerate(ctrl_joint_names) if "wrist" in n]   # 제어 관절 순서 [왼, 오른]
        self.wrist_index = torch.tensor(self.wrist_ids, device=self.device)               # GPU 인덱스 (list 로 인덱싱하면 호출마다 CPU->GPU 복사 = 동기화)
        self.waist_ctrl_id = ctrl_joint_names.index("waist_joint")
        self.yaw_ctrl_ids = [ctrl_joint_names.index("right_shoulder_1"), ctrl_joint_names.index("left_shoulder_1")]   # 어깨 yaw [오른, 왼]
        self.disturbance = JointDisturbance(
            rand_cfg, N,
            waist_id=self.ctrl_joint_ids[self.waist_ctrl_id],
            arm_ids=[self.ctrl_joint_ids[i] for i, n in enumerate(ctrl_joint_names) if "shoulder" in n or "elbow" in n],
            wrist_ids=[self.ctrl_joint_ids[i] for i in self.wrist_ids],
            device=self.device,
        )
        self.sensor_noise = SensorNoise(rand_cfg, self.motors.masks["tmotor"], self.wrist_ids, N)        # 관측 관절 값 잡음

        # ---- 센서·물리 스텝 기록 ----
        robot_spec = RobotSpec()
        self.wrist_body_ids = [self.robot_interface.body_to_idx["left_wrist"], self.robot_interface.body_to_idx["right_wrist"]]
        self.shoulder_body_ids = [self.robot_interface.body_to_idx["left_shoulder_2"], self.robot_interface.body_to_idx["right_shoulder_2"]]   # 어깨 pitch 관절 = 위팔 시작점
        self.sensing = StickSensing(self.robot, self.contact_L, self.contact_R, self.self_contacts, self.self_kind,
                                    self.wrist_body_ids, robot_spec.tip_offset_left, robot_spec.tip_offset_right,
                                    self.scene.env_origins, self.device)
        self.substep_record = SubstepRecord(N, self.cfg.decimation, self.device)
        self.sim_inputs = SimInputs(self.robot, self.robot_interface, self.sensing.wrist_body_ids, N, self.device)   # 행동·보상·관측 입력 (고정 주소)
        self.action_in = torch.zeros((N, self.cfg.action_space), device=self.device)       # 정책 출력 복사 (고정 주소)
        self.target_joint_pos = torch.zeros((N, len(self.ctrl_joint_ids)), device=self.device)   # 이번 정책 스텝 관절 목표 (USD 관절각, 고정 주소)
        self._substep = 0                                                                # 이번 정책 스텝에서 몇 번째 물리 스텝인지

        # ---- 시작 자세, 보상 ----
        self.robot_initializer = RobotInitializer(device=self.device, cfg=self.cfg.robot_initializer, ctrl_joint_names=ctrl_joint_names)
        # 정렬 목표 허리의 거리 조건에 어깨 높이가 필요 (허리·yaw 회전과 무관한 상수)
        shoulder_z = (self.robot.data.body_pos_w[0, self.shoulder_body_ids, 2] - self.scene.env_origins[0, 2]).mean().item()
        print(f"[DrumRobotEnv] 어깨 높이 z_S = {shoulder_z:.3f} m (env 좌표)")
        self.align_cmd = AlignmentCommand(self.cfg.alignment, ctrl_joint_names, N, M, self.step_dt, max_lookahead_step,
                                          shoulder_z, self.device)                       # 정렬 목표 (보상·관측이 읽음)
        self.reward_computer = RewardComputer(self.cfg.reward, ctrl_joint_names, N, low, high, self.device)

        # ---- 손 배정 (스티킹 플래너): 손별 다음 음표 -> 가상 타격의 담당 손, 정렬 보상, 관측 ----
        self.hands = NoteAssigner(self.cfg.planner, self.step_dt, list(self.instruments.all.keys()), rds_cfg.num_hits,
                                  max_lookahead_step, self.episode_length_step, N, self.device)

        # ---- 관측 ----
        self.obs_builder = ObservationBuilder(self.cfg.observation, self.cfg.observation_space, self.motors, N, M, low, high, self.drum_rand.default_pos + torch.tensor([0.0, 0.0, self.cfg.drum_scene.robot_waist_joint_offset_z], device=self.device),
                                              self.waist_ctrl_id, self.yaw_ctrl_ids, self.step_dt, self.device)

        # ---- 로그, 시각화 ----
        self.logger = EnvLogger(
            num_envs=N,
            device=self.device,
            cfg=LoggerCfg(
                interval=2000,
                sample_env_id=0,
                groups=(
                    ("rew_total",),                                                 # 총 보상
                    ("rew_align", "align_waist_err_deg", "align_yaw_err_deg"),     # 정렬
                    ("rew_act_rate",),                                              # 행동 변화 (모든 관절)
                    ("rew_vel",),
                ),
            ),
        )
        # 행동·물리 스텝·보상·관측 계산 CUDA Graph (cfg.cuda_graph.enabled 끄면 그대로 실행). 물리 스텝은 번호 i 가 커널 인자라 번호마다 하나
        self.action_graph = StepGraph(self.cfg.cuda_graph, self._compute_action, self, self.device)
        self.substep_graphs = [StepGraph(self.cfg.cuda_graph, functools.partial(self._compute_substep, i), self, self.device)
                               for i in range(self.cfg.decimation)]
        self.reward_graph = StepGraph(self.cfg.cuda_graph, self._compute_rewards, self, self.device)
        self.obs_graph = StepGraph(self.cfg.cuda_graph, self._compute_observations, self, self.device)
        self.visualizer = Visualizer(self.cfg.visualizer, list(self.instruments.all.keys()), N,
                                     near_time=hit_window_step / (max_lookahead_step - 1))

    def step(self, action: torch.Tensor):
        # Isaac Lab 2.3.2 DirectRLEnv.step 복사. 바꾼 곳은 리셋 부분뿐 (Isaac Lab 을 올리면 원본과 다시 맞춰 볼 것)
        # 원본은 reset_buf.nonzero() 로 리셋할 env 를 찾음 = 매 스텝 GPU -> CPU 동기화 (CPU 가 GPU 작업이 다 끝날 때까지 대기)
        # 여기 종료는 시간 초과뿐이고 모든 env 가 같은 스텝에 시작하므로 (_reset_idx 는 전체만) 리셋 시점을 CPU 사본 steps_cpu 로 정함
        # GPU 판정 (reset_buf) 과 다르면 _assert_async 가 멈춤 (동기화 없음)
        action = action.to(self.device)
        if self.cfg.action_noise_model:
            action = self._action_noise_model(action)

        self._pre_physics_step(action)

        is_rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()

        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self._apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
                self.sim.render()
            self.scene.update(dt=self.physics_dt)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        self.reset_terminated[:], self.reset_time_outs[:] = self._get_dones()
        self.reset_buf = self.reset_terminated | self.reset_time_outs
        self.reward_buf = self._get_rewards()

        # (바꾼 곳) 리셋: 시간 초과 스텝이면 전체 env
        if self.steps_cpu >= self.episode_length_step - 1:
            torch._assert_async(self.reset_buf.all(), "reset_buf differs from the CPU episode clock (expected all envs)")
            self._reset_idx(self.robot._ALL_INDICES)
            if self.sim.has_rtx_sensors() and self.cfg.num_rerenders_on_reset > 0:
                for _ in range(self.cfg.num_rerenders_on_reset):
                    self.sim.render()
        else:
            torch._assert_async(~self.reset_buf.any(), "reset_buf differs from the CPU episode clock (expected no env)")

        if self.cfg.events:
            if "interval" in self.event_manager.available_modes:
                self.event_manager.apply(mode="interval", dt=self.step_dt)

        self.obs_buf = self._get_observations()

        if self.cfg.observation_noise_model:
            self.obs_buf["policy"] = self._observation_noise_model(self.obs_buf["policy"])

        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def _setup_scene(self):
        parts = DrumScene(self.cfg.drum_scene, self.scene, self.device)
        self.robot, self.drums = parts.robot, parts.drums                          # Isaac Lab·tests 가 env.robot 등으로 직접 씀
        self.contact_L, self.contact_R = parts.contact_L, parts.contact_R
        self.self_contacts, self.self_kind = parts.self_contacts, parts.self_kind

    def _pre_physics_step(self, actions: torch.Tensor):
        # 행동 -> 누적 관절 목표 -> 실기 명령 해상도 -> USD 관절 순서 (물리 스텝마다 _apply_action 이 적용)
        # 입력 복사 (Graph 밖: 정책 출력·시뮬레이터 값은 주소가 매번 다름) -> GPU 계산 (Graph)
        self.action_in.copy_(actions)
        self.sim_inputs.read_state()
        self.action_graph()
        self._substep = 0

    def _compute_action(self):
        # GPU 계산만 (_compute_rewards 와 같은 조건). 결과는 self.target_joint_pos 에 제자리로
        robot_q = self.motors.feedback_pos(self.sim_inputs.joint_pos)            # max_lead 기준 = 실기 피드백 값
        target_q = self.action.process(self.action_in, robot_q)
        self.target_joint_pos.copy_(self.robot_interface.to_usd_target(self.motors.command_pos(target_q)))
        # NaN 행동: PhysX 에 쓰기 전에 GPU 에서 검사 (CPU 동기화 없음). 걸리면 그 자리에서 CUDA device-side assert 로 멈춤
        torch._assert_async(~torch.isnan(self.action.actions).any(), "NaN actions")

    def _apply_action(self):
        # 물리 스텝마다: 시뮬레이터 값 복사 (Graph 밖) -> 직전 상태 기록·지연된 명령·외란 (Graph, 물리 스텝 번호마다 하나)
        self.sim_inputs.read_state()
        self.sim_inputs.read_wrist_velocity()
        self.substep_graphs[self._substep]()
        self._substep += 1

    def _compute_substep(self, i: int):
        # 물리 스텝 i: 이번 물리 스텝 직전 상태 기록 (타격 판정용) -> 지연된 명령 적용 -> 외란 (Isaac Lab 목표 버퍼에 제자리로 씀)
        inp = self.sim_inputs
        self.substep_record.record(
            i,
            tip_vz=self.sensing.tip_velocity_of(inp.wrist_quat, inp.wrist_com_vel, inp.wrist_ang_vel)[..., 2],
            tip_xy=self.sensing.tip_position_of(inp.wrist_pos, inp.wrist_quat)[..., :2],
            wrist_vel=-inp.joint_vel[:, self.wrist_index],                       # 내려치는 방향 + (손목 각도는 드는 쪽이 +)
            wrist_pos=inp.joint_pos[:, self.wrist_index],
        )
        self.robot.set_joint_position_target(self.motors.delay.apply(self.target_joint_pos), joint_ids=self.robot_interface.ctrl_joint_index)
        self.disturbance.apply(self.robot, self.physics_dt)

    def check_nan(self):
        # PPO 업데이트 전에 (train.py): 지난 업데이트 뒤로 보상·관측에 NaN 이 있었으면 멈춤. 여기서만 GPU -> CPU 동기화
        seen = self.nan_seen.tolist()
        if any(seen):
            raise RuntimeError("NaN " + ", ".join(n for n, s in zip(("reward", "obs"), seen) if s))

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # 시간 초과만 (넘어짐 같은 실패 종료 없음)
        self.steps += 1
        self.steps_cpu += 1
        time_out = self.steps >= self.episode_length_step - 1
        died = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        return died, time_out

    def _get_rewards(self) -> torch.Tensor:
        # 시뮬레이터 값 복사 (Graph 밖) -> GPU 계산 (Graph) -> 로그·화면 표시 (Graph 밖, 파이썬 상태)
        # Graph 출력은 다음 replay 가 덮어씀: 로그·화면 표시는 여기서 바로 다 읽고, 밖으로 나가는 보상·평균은 복사
        self.sim_inputs.read_state()
        self.sim_inputs.read_wrist_velocity()
        out = self.reward_graph()
        self.logger.add(out.log)
        self.logger.maybe_flush()
        self.extras["log"] = dict(zip(out.log.keys(), out.log_mean.clone().unbind()))   # 텐서보드: skrl 이 "Info / 키" 로 기록 (전체 env 평균)
        self.visualizer.step(out.next_hits, out.tip_pos, out.hit_per_arm)
        return out.reward.clone()

    def _compute_rewards(self) -> RewardStep:
        # GPU 계산만 (시뮬레이터 읽기·CPU 동기화·파이썬 상태 없음): 입력 = SimInputs 버퍼, 접촉 센서 history, 물리 스텝 기록, 구성 요소 상태
        inp = self.sim_inputs
        tip_pos = self.sensing.tip_position_of(inp.wrist_pos, inp.wrist_quat)                  # (N, 2, 3)
        tip_vel = self.sensing.tip_velocity_of(inp.wrist_quat, inp.wrist_com_vel, inp.wrist_ang_vel)   # (N, 2, 3)

        # 실제 타격: 물리 스텝별 접촉력 -> 스틱 타격 (정상 / 잘못된 접촉) -> 악보 채점
        rec = self.substep_record
        hits = self.stick_hit.step(
            contact_force=self.sensing.drum_contact_force(),
            tip_vz_pre=rec.tip_vz_pre,
            tip_xy=torch.cat([rec.tip_xy_pre[:, 1:], tip_pos[:, None, :, :2]], dim=1),   # (N, D, 2, 2) 물리 스텝별 그 스텝이 끝난 뒤 스틱 끝 xy
            wrist_vel_pre=rec.wrist_vel_pre,
            wrist_pos_pre=rec.wrist_pos_pre,
            steps=self.steps,
        )
        score = self.score_matcher.step(hits, self.steps, self.hit_pos)
        self_contact = self.sensing.self_contact()                                              # (N, 3)

        # 손 배정: 가상 타격 (정렬 학습용) -> 플래너 -> 목표별 담당 손, 손별 다음 음표 (self.hands.drum / t / valid)
        hands = self.hands
        next_hits = self.rds.get_next_hits(self.steps)                                          # (N, K, M+2) 다음 음표 (플래너·화면 표시)
        virtual, arm_matched = hands.step(self.score_matcher, self.steps, next_hits, tip_pos, tip_vel, self.drum_pos)

        # 정렬 목표: 가상 타격으로 직전 드럼, 배정으로 목표 드럼 -> 목표 허리·어깨 yaw 기준 궤적 (보상·관측이 읽음)
        joint_pos = inp.joint_pos
        align = self.align_cmd.update(
            joint_pos=joint_pos,
            hit_pos=self.hit_pos,
            arm_drum=hands.drum,
            arm_t=hands.t,
            arm_valid=hands.valid,
            hit_per_arm=virtual,
            waist_q=self.motors.feedback_pos(joint_pos)[:, self.waist_ctrl_id],   # 양자화된 허리 q0 (실기 측정값과 같은 엔코더 칸)
        )

        reward, reward_log = self.reward_computer.compute(
            align=align,
            joint_pos=joint_pos,
            joint_vel=inp.joint_vel,
            hit_pos=self.hit_pos,
            arm_drum=hands.drum,
            arm_t=hands.t,
            arm_valid=hands.valid,
            actions=self.action.actions,
            hits=hits,
            score=score,
            self_contact=self_contact,
            tip_pos=tip_pos,
            arm_matched=arm_matched,
        )

        self.nan_seen[0] |= torch.isnan(reward).any()
        return RewardStep(
            reward=reward,
            log=reward_log,
            log_mean=torch.stack([v.float().mean() for v in reward_log.values()]),
            next_hits=next_hits,
            tip_pos=tip_pos,
            hit_per_arm=hits.hit_per_arm,
        )

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES   # type: ignore[arg-type]
        if len(env_ids) != self.num_envs:
            raise ValueError(f"Only full resets are supported (shared episode clock steps_cpu, see step), got {len(env_ids)} of {self.num_envs} envs")
        super()._reset_idx(env_ids)             # type: ignore[arg-type]

        self.drum_rand.reset(env_ids, self.scene.env_origins)                    # 드럼 위치 노이즈 -> self.drum_pos
        self.rds.reset(env_ids)                                                  # 악보 (cfg.rds.score_ratio: 기본 MIDI 마디만)

        # 로봇 자세
        init_robot_pos, init_drum = self.robot_initializer.reset_init_pos(env_ids)
        joint_pos, joint_vel = self.robot_interface.reset(env_ids, init_robot_pos)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        self.obs_builder.reset(env_ids)
        self.motors.delay.reset(env_ids, joint_pos[:, self.ctrl_joint_ids])
        self.delay_rand.reset(env_ids)                  # 지연 다시 뽑기
        self.action.reset(env_ids, init_robot_pos)      # 누적 목표 = 시작 자세, 직전 행동 = 0
        self.disturbance.reset(env_ids)

        # 순서 의존: score_matcher 는 rds.reset 뒤 (새 악보로 매칭 범위), align_cmd 는 드럼 위치·행동 리셋 뒤 (드럼 쌍별 목표 허리 표, 시작 어깨 yaw)
        self.score_matcher.reset(env_ids, self.rds.get_rds())
        self.stick_hit.reset(env_ids)
        self.align_cmd.reset(env_ids, self.hit_pos, init_drum,
                             init_yaw=self.action.target_q[env_ids][:, self.yaw_ctrl_ids])   # 시작 θk_d = 시작 어깨 yaw
        self.reward_computer.reset(env_ids)

        # 손 배정
        self.hands.reset(env_ids)

        self.steps[env_ids] = 0
        self.steps_cpu = 0
        self.visualizer.reset(self.drum_pos)

    def _get_observations(self) -> dict:
        self.sim_inputs.read_state()                    # 리셋 뒤 값 (리셋된 env 는 시작 자세)
        return {"policy": self.obs_graph().clone()}     # 복사: skrl 이 직전 관측과 새 관측을 같이 들고 있음

    def _compute_observations(self) -> torch.Tensor:
        # GPU 계산만 (_compute_rewards 와 같은 조건)
        # 관절: 실제 값 -> 측정 잡음 (학습용 흉내) -> 실기가 받는 값 (양자화, 손목 차분 속도)
        inp = self.sim_inputs
        joint_pos, joint_vel = self.sensor_noise.apply(inp.joint_pos, inp.joint_vel)
        joint_pos, joint_vel = self.obs_builder.measured_joint_state(joint_pos, joint_vel)
        al = self.align_cmd.target()                                            # 정렬 목표 (리셋된 env 는 리셋 값)
        obs = self.obs_builder.pack(
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            target_q=self.action.target_q,
            tip_pos=self.sensing.tip_position_of(inp.wrist_pos, inp.wrist_quat),   # (N, 2, 3)
            hit_pos=self.hit_pos,
            arm_drum=al.arm_drum,                                               # 손별 목표 드럼 (다음 음표, 없으면 직전 드럼)
            arm_t=self.hands.t,
            waist_ref=al.waist_ref, waist_vel_ref=al.waist_vel_ref,
            yaw_ref=al.yaw_ref, yaw_vel_ref=al.yaw_vel_ref,
            last_action=self.action.actions,
            max_lead=self.action.max_lead,
        )
        self.nan_seen[1] |= torch.isnan(obs).any()
        return obs

"""
실기 모터 경로: 관절각 <-> 모터각, 모터 종류별 피드백·명령 해상도, 명령 지연

Motor        모터 종류 하나의 규약 (모터각 공간). 기본은 양자화 없음
├ TMotor     MIT 프로토콜 (허리·어깨·팔꿈치): 위치 16비트 / 속도 12비트 피드백, 위치 명령 16비트 버림
└ MaxonMotor 엔코더 (손목): 위치 = 엔코더 카운트, 속도 피드백 없음 (관측에서 위치 차분), 명령은 CST 라 양자화 없음
RobotMotors  이 로봇의 모터 9개: 관절 <-> 모터 매핑(방향·0점) + 종류별 규약을 관절 텐서 (N, 9) 에 한 번에 적용
             (종류별 식을 9개 전체에 계산하고 종류 마스크로 골라 합침 -> 관절을 잘라내고 다시 합치는 연산이 없음)
ControlDelay 보낸 위치 명령이 모터에 닿기까지의 지연 (물리 스텝 단위). RobotMotors.delay
             (env별 지연 값을 정하는 건 randomization.py: 여기는 정해진 지연대로 늦추기만 함)
"""

from __future__ import annotations

import math

import torch                                                    # pyright: ignore[reportMissingImports]

from isaaclab.utils import configclass                          # pyright: ignore[reportMissingImports]

_TWO_PI = 6.283185      # 엔코더 한 바퀴 [rad]. 기존 학습 값 그대로 (math.tau 와 5e-7 차이 -> 바꾸면 엔코더 칸 위치가 미세하게 달라짐)


@configclass
class TMotorCfg:
    p_limit: float = 12.5       # [rad] MIT 위치 범위 ± (motors.json mit_p_limit)
    v_limit: float = 50.0       # [rad/s] MIT 속도 범위 ± (motors.json mit_v_limit)
    pos_bits: int = 16          # 위치 피드백
    vel_bits: int = 12          # 속도 피드백
    cmd_bits: int = 16          # 위치 명령 (floatToUint 버림)


@configclass
class MaxonMotorCfg:
    counts: int = 4096          # 엔코더 한 바퀴 카운트
    gear: int = 35              # 감속비 (관절 한 바퀴 = counts × gear 카운트)


@configclass
class RobotMotorsCfg:
    # 모터 id 0~8 순서 (motors.json 과 같은 값)
    #   0 허리, 1 오른 어깨 yaw, 2 왼 어깨 yaw, 3 오른 어깨 pitch, 4 오른 팔꿈치, 5 왼 어깨 pitch, 6 왼 팔꿈치, 7 오른 손목, 8 왼 손목
    kind: tuple = ("tmotor", "tmotor", "tmotor", "tmotor", "tmotor", "tmotor", "tmotor", "maxon", "maxon")   # 모터 종류
    dir_sign: tuple = (-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0)    # direction_sign: 모터각 = (관절각 - init) × sign
    init_deg: tuple = (10.0, 90.0, 90.0, 0.0, 90.0, 0.0, 90.0, 90.0, 90.0)  # initial_joint_angle [deg]
    tmotor: TMotorCfg = TMotorCfg()
    maxon: MaxonMotorCfg = MaxonMotorCfg()
    quantize_feedback: bool = True  # 관측에 피드백 해상도 적용 (보상은 실제 값)
    quantize_command: bool = True   # 명령에 해상도 적용


class Motor:
    has_vel_feedback = True     # False 면 관측 속도 = 위치 차분 (실기 obs_builder)

    # 입력·출력 모두 모터각 공간. 양자화가 없으면 입력을 그대로 돌려줌 (RobotMotors 가 그 종류 관절은 손대지 않음)
    def feedback_pos(self, m: torch.Tensor) -> torch.Tensor:
        return m

    def feedback_vel(self, v: torch.Tensor) -> torch.Tensor:
        return v

    def command_pos(self, m: torch.Tensor) -> torch.Tensor:
        return m


class TMotor(Motor):
    def __init__(self, cfg: TMotorCfg):
        self.p_limit, self.v_limit = cfg.p_limit, cfg.v_limit
        self.pos_res = 2 * cfg.p_limit / (2 ** cfg.pos_bits - 1)    # 25 / 65535 [rad]
        self.vel_res = 2 * cfg.v_limit / (2 ** cfg.vel_bits - 1)    # 100 / 4095 [rad/s]
        self.cmd_res = 2 * cfg.p_limit / (2 ** cfg.cmd_bits - 1)    # 25 / 65535 [rad]

    def feedback_pos(self, m):
        return torch.floor((m + self.p_limit) / self.pos_res) * self.pos_res - self.p_limit        # −12.5 + k·칸

    def feedback_vel(self, v):
        return torch.floor((v + self.v_limit) / self.vel_res) * self.vel_res - self.v_limit        # −50 + k·칸

    def command_pos(self, m):
        return torch.floor((m + self.p_limit) / self.cmd_res) * self.cmd_res - self.p_limit        # 버림


class MaxonMotor(Motor):
    has_vel_feedback = False

    def __init__(self, cfg: MaxonMotorCfg):
        self.pos_res = _TWO_PI / (cfg.gear * cfg.counts)                # [rad] 관절각 기준 한 카운트

    def feedback_pos(self, m):
        return torch.floor(m / self.pos_res) * self.pos_res              # k·칸


class ControlDelay:
    # 명령 지연 (물리 스텝 단위, 순환 버퍼). max_steps = 버퍼 크기 (가장 긴 지연), 0이면 미사용
    def __init__(self, max_steps: int, num_envs: int, num_joints: int, device):
        self.delay_max = int(max_steps)
        self.env_arange = torch.arange(num_envs, device=device)
        self.buf = torch.zeros((self.delay_max + 1, num_envs, num_joints), device=device)   # 지난 목표들
        self.ptr = torch.zeros((1,), dtype=torch.long, device=device)   # 이번 목표를 넣은 칸 (GPU: 파이썬 숫자면 CUDA Graph replay 때 안 바뀜, 0-dim 이면 인덱싱이 .item() 동기화)
        self.env_delay = torch.zeros((num_envs,), dtype=torch.long, device=device)        # env별 지연 (set_delay 로 정함)

    def set_delay(self, env_ids, steps: torch.Tensor):
        self.env_delay[env_ids] = steps

    def apply(self, target: torch.Tensor) -> torch.Tensor:
        # 이번 목표를 넣고 env마다 지연만큼 전 목표를 꺼냄 (지연 0이면 이번 목표)
        if self.delay_max <= 0:
            return target
        n = self.delay_max + 1
        self.ptr.add_(1).remainder_(n)                           # 제자리 갱신 (주소 고정)
        self.buf.index_copy_(0, self.ptr, target.unsqueeze(0))
        idx = (self.ptr - self.env_delay) % n                    # (N,) env별 읽을 칸
        return self.buf[idx, self.env_arange]                    # (N, 9)

    def reset(self, env_ids: torch.Tensor, target: torch.Tensor):
        # 버퍼를 리셋 자세로 채움 (안 하면 새 에피소드 첫 스텝에 이전 에피소드 목표가 적용됨)
        if self.delay_max <= 0:
            return
        self.buf[:, env_ids, :] = target


class RobotMotors:
    def __init__(self, cfg: RobotMotorsCfg, ctrl_joint_names: list[str], joint_name_to_motor: dict,
                 num_envs: int, max_delay_steps: int, device):
        self.cfg = cfg
        motor_ids = [joint_name_to_motor[n] for n in ctrl_joint_names]  # 제어 관절 순서 -> 모터 id
        self.sign = torch.tensor([cfg.dir_sign[m] for m in motor_ids], device=device).unsqueeze(0)                 # (1, 9)
        self.init = torch.tensor([math.radians(cfg.init_deg[m]) for m in motor_ids], device=device).unsqueeze(0)   # (1, 9) [rad]
        self.types: dict[str, Motor] = {"tmotor": TMotor(cfg.tmotor), "maxon": MaxonMotor(cfg.maxon)}
        kinds = [cfg.kind[m] for m in motor_ids]
        self.masks = {k: torch.tensor([kk == k for kk in kinds], device=device).unsqueeze(0) for k in self.types}   # 종류별 (1, 9)
        self.no_vel_feedback_ids = [i for i, k in enumerate(kinds) if not self.types[k].has_vel_feedback]          # 속도 = 위치 차분인 관절 (손목)
        self.delay = ControlDelay(max_delay_steps, num_envs, len(ctrl_joint_names), device)   # 명령 지연

    def _apply(self, x: torch.Tensor, m: torch.Tensor, fn: str, offset: torch.Tensor | None) -> torch.Tensor:
        # x: 관절 공간 값, m: 같은 값의 모터 공간. 종류별 식을 관절 전체에 계산 -> 관절 공간으로 되돌려 그 종류 관절만 골라 씀
        # 양자화 없는 종류의 관절은 x 를 그대로 둠 (모터 공간 왕복에 의한 부동소수 오차도 없음)
        out = x
        for k, motor in self.types.items():
            y = getattr(motor, fn)(m)
            if y is not m:
                y = y * self.sign if offset is None else y * self.sign + offset
                out = torch.where(self.masks[k], y, out)
        return out

    def feedback_pos(self, q: torch.Tensor) -> torch.Tensor:
        # 실기가 읽어 주는 위치: 관절각 -> 모터각 -> 칸 버림 -> 관절각
        if not self.cfg.quantize_feedback:
            return q
        return self._apply(q, (q - self.init) * self.sign, "feedback_pos", self.init)

    def feedback_vel(self, v: torch.Tensor) -> torch.Tensor:
        # 실기가 읽어 주는 속도 (속도 피드백 없는 모터는 그대로 -> 관측에서 위치 차분으로 덮어씀)
        if not self.cfg.quantize_feedback:
            return v
        return self._apply(v, v * self.sign, "feedback_vel", None)

    def command_pos(self, q: torch.Tensor) -> torch.Tensor:
        # 실기에 보내는 위치 명령
        if not self.cfg.quantize_command:
            return q
        return self._apply(q, (q - self.init) * self.sign, "command_pos", self.init)

# DrumRobot — 강화학습 기반 드럼 연주 로봇

**Isaac Lab** 를 사용해 양팔 9-DOF 로봇이 MIDI 악보를 따라 드럼을 연주하도록 훈련하는 강화학습 프로젝트.

## 개발 환경

| 항목 | 내용 |
|------|------|
| OS | Ubuntu 22.04.5 |
| GPU | RTX 4070 SUPER |
| CUDA | 12.8 |
| Driver | 580.x |
| Isaac Sim | 4.5 |
| Isaac Lab | 2.3.0 |
| Python | 3.10 |
| RL 프레임워크 | skrl 1.4.3+ |

---

## 문서

- [Isaac Lab 공식 문서](https://isaac-sim.github.io/IsaacLab/main/source/setup/ecosystem.html)
- [Isaac Lab Github Code](https://github.com/isaac-sim/IsaacLab)
- [SKRL 공식 문서](https://skrl.readthedocs.io/en/latest/#)
- [한국어 튜토리얼](https://wikidocs.net/book/18009)

---

## 환경 구축

본 프로젝트는 Isaac Lab 공식 레포에 **외부 extension** 으로 얹어 사용한다.

### 1. Isaac Lab 클론

```bash
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
```

### 2. drum_robot extension 배치

IsaacLab 루트에서:

```bash
git clone https://github.com/KIST-delight-robotics/DrumRobot-RL.git source/extensions/drum_robot
```

결과 구조:

```
IsaacLab/
├── isaaclab.sh                  # 공식 실행 런처
└── source/
    └── extensions/
        └── drum_robot/          # ← 본 프로젝트
            ├── extension.toml
            ├── pyproject.toml
            └── drum_robot/
```

- `extension.toml` → Isaac Sim (Kit) 이 extension으로 인식.
- `pyproject.toml` → Isaac Lab 설치 과정에서 `pip install -e .` 로 파이썬 패키지로 등록.

### 3. 실행 위치

이후의 모든 명령은 `source/extensions/drum_robot/` 디렉토리 기준이다. `../../../isaaclab.sh` 가 IsaacLab 루트의 공식 런처를 가리킨다.

```bash
cd source/extensions/drum_robot
```

---

## 실행

### 가상 환경
```bash
conda activate env_isaaclab
```
```bash
conda deactivate
```

### 아이작 심 (빈 프로젝트)
```bash
../../../isaaclab.sh -s
```

### 학습

```bash
../../../isaaclab.sh -p drum_robot/scripts/reinforcement_learning/skrl/train.py \
  --task=DrumRobot-drum_robot-Direct-v0 \
  --num_envs=4096 \
  --headless
```

### 체크포인트 이어서 학습

```bash
../../../isaaclab.sh -p drum_robot/scripts/reinforcement_learning/skrl/train.py \
  --task=DrumRobot-drum_robot-Direct-v0 \
  --num_envs=4096 \
  --headless \
  --checkpoint="logs/skrl/drum_robot/.../checkpoints/agent_XX.pt"
```

### 텐서보드
```bash
tensorboard --logdir logs/
```

### 시각화

```bash
../../../isaaclab.sh -p drum_robot/scripts/reinforcement_learning/skrl/play.py \
  --task=DrumRobot-drum_robot-Direct-v0 \
  --num_envs=1 \
  --checkpoint="logs/skrl/drum_robot/.../checkpoints/agent_XX.pt"
```

---

## 디렉토리 구조 트리

```
source/extensions/drum_robot/drum_robot/
├── assets/drum_robot/                       # 로봇·드럼 자산
│   ├── config/                              # robot articulation cfg
│   ├── urdf/                                # URDF 원본
│   └── usd/                                 # IsaacSim 용 USD
│
├── scripts/reinforcement_learning/skrl/     # 학습·평가 진입 스크립트
│   ├── train.py
│   └── play.py
│
├── tasks/drumrobot/                         # RL 환경 정의
│   ├── drumrobot_env.py                     # DirectRLEnv 본체 (오케스트레이터)
│   ├── drumrobot_cfg.py                     # 환경 cfg
│   ├── specs.py                             # 드럼·로봇 제원 (env/, components/ 가 함께 씀)
│   ├── env/                                 # 시뮬레이터(Isaac Lab)에 붙는 부분
│   │   ├── scene.py                         # 장면 설정·구성 (로봇 USD·액추에이터, 드럼, 접촉 센서)
│   │   ├── contact.py                       # 접촉 센서 (상대 부위별 접촉력만 물리 스텝마다 갱신)
│   │   ├── robot_interface.py               # 로봇 관절 읽고 쓰기 (USD 관절각 <-> 로봇 관절각, 관절 제한)
│   │   ├── motor.py                         # 실기 모터 경로 (관절각 <-> 모터각, 엔코더·명령 해상도, 명령 지연)
│   │   ├── action.py                        # 행동 -> 누적 관절 목표 (실기 호스트와 같은 식)
│   │   ├── randomization.py                 # 도메인 랜덤화 (명령 지연 값, 외란 토크, 드럼 재질, 드럼 위치 노이즈)
│   │   ├── sensing.py                       # 스틱 끝 위치·속도, 접촉 지점, 드럼 접촉력, 자기 충돌
│   │   ├── substep_record.py                # 물리 스텝별 기록 (StickHitDetector 입력)
│   │   ├── observation.py                   # 관측 (노이즈·양자화, 목표 각도, 정규화·묶기)
│   │   └── visualizer.py                    # 화면 표시 (다음 음표·타격 마커)
│   ├── agents/
│   │   └── skrl_ppo_cfg.yaml                # PPO 하이퍼파라미터
│   └── components/                          # 드럼 연주 규칙 (시뮬레이터를 모름: 악보, 판정, 손 배정, 보상)
│       ├── robotic_drum_score.py            # 악보 (RDS): 리셋마다 MIDI 마디 / 무작위 악보를 섞어 env 별 (T, M) 악보, 다음 K 개 음표
│       ├── midi_score_bank.py               # MIDI 파일 -> 마디 악보 모음, 가중치 뽑기
│       ├── random_score.py                  # 무작위 악보 (BPM·간격·드럼 반복 확률)
│       ├── stick_hit_detector.py            # 스틱 타격 판정 (물리 스텝별 접촉력 -> 정상 타격 / 잘못된 접촉 / 얹어 두기) -> StickHits
│       ├── score_matcher.py                 # 악보 채점 (타격 <-> 음표: 맞힘 / 시간 오차 / 잘못 침 / 놓침) -> ScoreResult
│       ├── note_assigner.py                 # 음표 <-> 손 배정 (스티킹 플래너), 손별 다음 음표, 가상 타격
│       ├── alignment_command.py             # 정렬 목표: 손별 목표 드럼 -> 목표 허리·어깨 yaw 기준 궤적 (보상·관측이 읽음) -> AlignmentTarget
│       ├── sticking_planner.py              # 손 배정 최적화 (2^K 조합 탐색, 확정 표) -> StickingPlan
│       ├── reward.py                        # 보상 (정렬, 타격·놓침·잘못 침, 손목 내려치기, 자기 충돌, 스틱 거리)
│       ├── robot_initializer.py             # 리셋 시작 자세 (드럼 쌍 타격점 IK + 손목 대기 각도 + 허리·yaw 노이즈)
│       └── ik_solver.py                     # 기하 역기구학 (스틱 끝 -> 관절각, 관절 제한 = specs)
│
└── utils/
    └── logger.py                            # 학습 로그 누적·출력
```
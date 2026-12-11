"""
[확인용 임시 스크립트] 정해진 곡(MIDI 파일, RDS 텍스트)으로 play: 모델끼리 같은 곡, 같은 조건으로 비교

play.py를 그대로 실행하고, 환경 생성(gym.make)만 감싸서 아래를 적용 (레포 코드는 그대로)
    곡       : --song 이 .mid 면 MIDI, 아니면 RDS 텍스트
               MIDI = 파일 전체를 한 곡으로. 읽기·드럼 대응·세기 환산·느리게 배율(slow_factor)·첫 음표 앞 빈 시간은 학습 악보(midi_score_bank.py)와 같음
                      킥·페달 하이햇은 버림, 한 순간에 드럼 3개 이상이면 센 것 2개만 남김 (학습은 그런 마디를 통째로 뺌)
               RDS 텍스트 (bpm, 행마다 t += 박 × 100 / bpm, 드럼 번호 - 1 = 시뮬 드럼, 9 오픈 하이햇 -> 하이햇, 킥은 버림)
    길이     : 에피소드 = 마지막 음 + 1초 (정책 관측에 에피소드 시간이 없어서 5초보다 길어도 됨)
    고정     : 드럼 위치 노이즈 0, 시작 자세 = 스네어·스네어 쌍 (관절 노이즈 0), 손 배정 = 플래너 (악보의 R/L은 안 씀)
    기록     : 아래 SongRecorder (θ0·θ1·θ2 desired / RL_desired / output, 다음 음표, 가상 타격), 1초마다 CSV 덮어쓰기
    종료     : 곡이 끝나면 (에피소드 마지막 스텝) CSV·정보 txt 저장, 요약 출력 후 시뮬레이션 종료
    저장     : logs/play_song/<곡>/<학습 폴더>__<체크포인트>__<실행 시각>.csv / .txt
               + <같은 이름>_q.csv : 물리 스텝마다 q0~q8 의 명령·보낸 목표·실제 각도·속도·토크 + 실제 타격·음표 결과 (열 설명은 아래 Q_COLS)
    그래프   : python3 drum_robot/scripts/tests/plot_q.py [<..._q.csv>]   (실기 plots/plot_q.py 와 같은 창 10개 + 타격 표시. 인자 없으면 가장 최근 기록)
    호환     : 관측 105, 85로 학습한 예전 모델은 재생할 때만 예전 관측으로 바꿔 끼움 (레포 파일은 그대로)
               --compat auto (기본): 학습 폴더 params/env.yaml의 observation_space가 105면 old1, 85면 old2, 아니면 none
               old1 = 다음 타격 3개 + 정렬 오차 칸 없음 (10-21 13:48 ~ 10-22 오전 모델)
               old0 = old1 + 쉬는 손 드럼 칸 0 (10-21 11:41 이전 모델)
               old2 = θ0* 진행률 칸 없음 (관측 85, 11-09 시간 기준 속도 벌 전 모델. 보상은 지금 reward.py로 기록)
               --freeze auto (기본): 환경이 허리·어깨 yaw 외 관절을 고정. 단 2026-10-22 14:33 ~ 16:46에 시작한 학습은
                                     관절을 풀고 학습했으므로 재생 때도 풀어 줌 (yes = 항상 고정, no = 항상 풂)

실행 (레포 루트에서)
    MIDI: ~/RL_workspace/IsaacLab/isaaclab.sh -p drum_robot/scripts/tests/play_song.py --song=<drum_robot/MIDIs/....mid> \
        --task=DrumRobot-drum_robot-Direct-v0 --num_envs=1 --checkpoint <.../checkpoints/best_agent.pt>
    RDS 텍스트: 곡 전용 실행 파일 play_drumsolo.py, play_snare0.py (--song 만 빼고 같은 옵션)
    옵션: --print_s 0.25, --save_s 1.0, 그 밖은 play.py와 같음
    --waist_gain 180,5,0.08 : 재생할 때만 허리 Kp,Kd,armature 를 바꿈 (없으면 drumrobot_cfg.py 값. 레포 cfg는 그대로)
    --slow 2 : 곡을 2배 느리게 (음표 시각 × 2 = bpm / 2). 저장은 logs/play_song/<곡>_slow/
"""

import argparse
import math
import os
import re
import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PLAY = HERE.parent / "reinforcement_learning" / "skrl" / "play.py"

# 이 스크립트 옵션만 떼어 내고 나머지는 play.py로 넘김
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--song", type=str, required=True)
_parser.add_argument("--print_s", type=float, default=0.25)
_parser.add_argument("--save_s", type=float, default=1.0)
_parser.add_argument("--checkpoint", type=str, required=True)     # 저장 이름에도 씀 (play.py에 그대로 넘김)
# _parser.add_argument("--compat", type=str, default="auto", choices=["auto", "none", "old0", "old1", "old2"])
_parser.add_argument("--compat", type=str, default="auto", choices=["auto", "none", "old0", "old1"])
_parser.add_argument("--freeze", type=str, default="auto", choices=["auto", "yes", "no"])
_parser.add_argument("--waist_gain", type=str, default=None, help="허리 Kp,Kd,armature (예: 180,5,0.08)")
_parser.add_argument("--slow", type=float, default=1.0, help="곡을 K배 느리게 (음표 시각 × K)")
_parser.add_argument("--waist_ref", type=str, default="step", choices=["step", "jerk"], help="jerk = 관측 θ0* 칸에 최소 저크 θ0_d (재생만)")
_args, _rest = _parser.parse_known_args()
sys.argv = [str(PLAY)] + _rest + [f"--checkpoint={_args.checkpoint}"]

# 실기 번호 -> 시뮬 드럼 (snare, floor, mid, high, hihat, ride, crash_r, crash_l)
NOTE_TO_DRUM = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 4}
START_PAIR = ("snare", "snare")


GRADES = []                                                          # 이벤트별 {시뮬 드럼: 세기 1~7} (실기 make_drum_event: 5·6열 = velocity_R, velocity_L)


def read_song(path: Path):
    # RDS 텍스트 -> bpm, [(시각 s, [시뮬 드럼, ...]), ...]  (실기 서버 make_drum_event와 같은 시간 계산)
    bpm, t, events = 100.0, 0.0, []
    for line in open(path):
        it = line.split()
        if not it:
            continue
        if it[0] == "bpm":
            bpm = float(it[1])
            continue
        if it[0] == "end":
            break
        t += float(it[1]) * 100.0 / bpm
        drums = sorted({NOTE_TO_DRUM[int(n)] for n in (it[2], it[3]) if int(n) != 0})   # 오른손, 왼손 열 (킥 열은 안 씀)
        if drums:
            events.append((t, drums))
            g = {}
            for n, v in ((it[2], it[4]), (it[3], it[5])):            # (오른손 음, 오른손 세기), (왼손 음, 왼손 세기)
                if int(n) != 0:
                    g[NOTE_TO_DRUM[int(n)]] = max(g.get(NOTE_TO_DRUM[int(n)], 0), int(v))   # 같은 드럼 두 손이면 센 쪽 (학습 악보와 같음)
            GRADES.append(g)
    if not events:
        raise SystemExit(f"타격이 없는 곡입니다: {path}")
    return bpm, events


def read_midi(path: Path, cfg):
    # MIDI 파일 전체 -> bpm, [(시각 s, [시뮬 드럼, ...]), ...]  (cfg = 환경 cfg. 학습 악보 midi_score_bank.py 와 같은 읽기·드럼 대응·세기 환산)
    #   시각 = slow_factor × (t - 파일 첫 음 시각) + 첫 음표 앞 빈 시간 (학습의 한 마디 악보와 같은 식, 마디로 자르지만 않음)
    from drum_robot.tasks.drumrobot.components.midi_score_bank import MidiScoreBank

    mc = cfg.rds.midi
    bpm, notes = MidiScoreBank.__new__(MidiScoreBank)._read_midi_file(path)   # [(시각 s, 악기, velocity)]. 읽기 함수만 씀 (마디 모음은 안 만듦)
    if not notes:
        raise SystemExit(f"타격이 없는 곡입니다: {path}")
    t0 = notes[0][0]
    start_s = cfg.rds.start_offset_steps * cfg.sim.dt * cfg.decimation
    by_t, n_skip = {}, 0
    for t, inst, vel in notes:
        if inst not in mc.note_to_drum_idx:                             # 킥·페달 하이햇, 모르는 악기
            n_skip += 1
            continue
        d = mc.note_to_drum_idx[inst]
        g = by_t.setdefault(mc.slow_factor * (t - t0) + start_s, {})
        g[d] = max(g.get(d, 0), 1 + int(6.0 * vel / 127.0 + 0.5))      # 세기 1~7, 같은 드럼 두 음이면 센 쪽
    if not by_t:
        raise SystemExit(f"손으로 치는 타격이 없는 곡입니다: {path}")
    for t in sorted(by_t):
        GRADES.append(by_t[t])
    print(f"[play_song] MIDI: 학습과 같이 {mc.slow_factor:g}배 느리게, 첫 음표 {start_s:.2f}s 뒤, 킥·페달 등 {n_skip}개 버림")
    return bpm / mc.slow_factor, [(t, sorted(by_t[t])) for t in sorted(by_t)]


SONG = Path(_args.song).resolve()
IS_MIDI = SONG.suffix.lower() == ".mid"
SLOW = _args.slow
BPM, EVENTS, SONG_LEN = 0.0, [], 0.0                                # load_song 이 채움


def load_song(cfg=None):
    # 곡 읽기. RDS 텍스트는 바로, MIDI 는 환경 cfg 와 학습 코드(torch)가 필요해서 앱이 뜬 뒤 _patched_make 에서 부름
    global BPM, EVENTS, SONG_LEN
    BPM, EVENTS = read_midi(SONG, cfg) if IS_MIDI else read_song(SONG)
    if SLOW != 1.0:                                                 # K배 느리게: 음표 시각 × K (= bpm / K)
        BPM, EVENTS = BPM / SLOW, [(t * SLOW, d) for t, d in EVENTS]
    SONG_LEN = EVENTS[-1][0] + 1.0                                  # 마지막 음 + 1초
    print(f"[play_song] 곡 {SONG.name} ({SLOW:g}배 느리게): {BPM:g} BPM, 타격 이벤트 {len(EVENTS)}개 "
          f"(두 드럼 이상 동시 {sum(len(d) > 1 for _, d in EVENTS)}개), 길이 {SONG_LEN:.2f}s")


if not IS_MIDI:
    load_song()
CKPT = Path(_args.checkpoint).resolve()
STEM = f"{CKPT.parents[1].name}__{CKPT.stem}__" + (f"slow{SLOW:g}x__" if SLOW != 1.0 else "") \
       + ("jerkref__" if _args.waist_ref == "jerk" else "") + time.strftime('%Y%m%d_%H%M%S')
OUT_DIR = REPO / "logs" / "play_song" / (f"{SONG.stem}_slow" if SLOW != 1.0 else SONG.stem)
OUT_CSV = OUT_DIR / f"{STEM}.csv"
OUT_TXT = OUT_DIR / f"{STEM}.txt"
OUT_Q = OUT_DIR / f"{STEM}_q.csv"                                   # 물리 스텝 기록 (plot_q.py)


def _train_obs_dim(ckpt: Path):
    # 학습 폴더 params/env.yaml에 남은 학습 당시 관측 크기 (없으면 None)
    p = ckpt.parents[1] / "params" / "env.yaml"
    m = re.search(r"^observation_space:\s*(\d+)", p.read_text(), re.M) if p.exists() else None
    return int(m.group(1)) if m else None


TRAIN_OBS = _train_obs_dim(CKPT)
# COMPAT = _args.compat if _args.compat != "auto" else {105: "old1", 85: "old2"}.get(TRAIN_OBS, "none")
COMPAT = _args.compat if _args.compat != "auto" else {105: "old1"}.get(TRAIN_OBS, "none")
UNFROZEN = ("2026-10-22_14-33-18", "2026-10-22_16-46-43")          # 이 사이에 시작한 학습만 관절을 풀고 학습 (나머지는 고정)
_run = CKPT.parents[1].name[:19]
FREEZE = not (UNFROZEN[0] <= _run < UNFROZEN[1]) if _args.freeze == "auto" else (_args.freeze == "yes")
print(f"[play_song] 학습 관측 {TRAIN_OBS}, 호환 모드 {COMPAT}, 관절 고정 {FREEZE}")

import gymnasium as gym                     # play.py가 쓰는 같은 모듈 (make만 감쌈)


# ============================================================
# 기록: 매 스텝 env 0번 (환경의 _get_rewards 뒤에 붙여서 기록, 환경 코드는 그대로)
#   desired    : 정렬 보상의 목표 (θ0 허리, θ1 오른 어깨 yaw, θ2 왼 어깨 yaw. 허리 = 쌍 표, 어깨 yaw = 같은 식으로 다시 계산)
#   RL_desired : 정책이 명령한 관절 목표 env.action.target_q (행동 = 목표 속도를 누적, 실제 ± max_lead 안으로 자름)
#   output     : 실제 관절 각도
#   + 손별 다음 음표(드럼, 남은 시간), 이번 스텝 가상 타격, 보상 항 (스텝당, env가 계산한 값 그대로), 에피소드 보상 합
# ============================================================
REW_KEYS = ["rew_align", "rew_act_rate", "rew_vel", "vel_gate"]     # reward.py RewardComputer.compute 의 로그 키
COLS = ["t", "waist_tgt", "waist_act", "yaw_r_tgt", "yaw_r_act", "yaw_l_tgt", "yaw_l_act",
        "note_l", "note_l_s", "note_r", "note_r_s", "hit_l", "hit_r",
        "waist_cmd", "yaw_r_cmd", "yaw_l_cmd"] + REW_KEYS + ["waist_ref"]
# <이름>_q.csv (plot_q.py 가 읽음): 물리 스텝마다 한 줄, env 0번. q 번호 = 모터 id (실기 policy.csv 의 q_cmd_N 과 같은 순서)
#   t [s], sub (0 = 정책이 새 명령을 낸 물리 스텝)
#   strike_l / strike_r : 그 시각에 끝난 정책 스텝 동안 스틱이 실제로 드럼을 친 것 "드럼:종류" (여러 개면 | 로 이음)
#                         matched 음표를 맞힘 / wrong 잘못 침 (범위 밖·두 번·다른 손·반경 밖) / hit 그 밖의 윗면 타격 / bad 밑면·옆면 접촉
#                         matched 는 "드럼:matched:거리" = 접촉 순간 스틱 끝 -> 그 손 타격점 xy 거리 [m] (score_matcher.py 판정과 같은 식)
#   note_l / note_r / note_u : 그 시각의 악보 음표 "드럼:hit|miss|pending" (담당 손별, u = 담당 손 없음)
#   관절마다 cmd (정책 명령 target_q), sent (그 물리 스텝에 보낸 목표 = 해상도·지연 적용 뒤), q (실제 각도) [rad], v [rad/s], tau (PD 토크) [N·m]
Q_COLS = ["t", "sub", "strike_l", "strike_r", "note_l", "note_r", "note_u"] \
         + [f"{v}_{i}" for i in range(9) for v in ("cmd", "sent", "q", "v", "tau")]


class SongRecorder:
    def __init__(self, env, print_s: float = 0.25, on_episode_end=None, on_step=None, tag: str = "play_song"):
        # on_episode_end(rows): 리셋을 만나면 직전 에피소드 기록을 넘김
        # on_step(step, rows) : 매 스텝 기록 뒤 호출 (주기 저장, 곡 끝 종료 등)
        from drum_robot.tasks.drumrobot.specs import Instruments

        env.cfg.cuda_graph.enabled = False              # 보상 계산을 감싸서 기록 -> CUDA Graph 끔 (replay 때 hook 이 안 불림). 첫 스텝 전이라 아직 캡처 전
        self.env = env
        self.al = env.align_cmd
        self.names = list(Instruments().all.keys())
        self.dt = env.step_dt
        self.horizon_s = (env.rds.max_lookahead_step - 1) * self.dt    # 남은 시간 1.0 = 이 초
        # self.print_every = max(1, round(print_s / self.dt))
        self.print_every = max(1, round(print_s / self.dt)) if print_s else 0   # print_s None -> 중간 출력 없음
        self.on_episode_end = on_episode_end
        self.on_step = on_step
        self.tag = tag
        self.rows = []
        self.prev_step = -1

        # 보상 항: compute 가 돌려주는 env별 로그를 잡아둠 (extras["log"]는 env 평균이라 안 씀)
        self.rew_log = {}
        self.rew_sum = {}                               # 이번 에피소드 env 0번 로그 합 (rew_*, n_*, *_matched_sum)
        orig_compute = env.reward_computer.compute
        def compute(*args, **kwargs):
            reward, log = orig_compute(*args, **kwargs)
            self.rew_log = log
            self.record_strikes(kwargs.get("hits"), kwargs.get("score"))
            return reward, log
        env.reward_computer.compute = compute

        orig = env._get_rewards
        def _get_rewards():
            reward = orig()
            self.record()
            return reward
        env._get_rewards = _get_rewards

        # 물리 스텝 기록 (<이름>_q.csv): _apply_action 뒤에 붙여서 그 물리 스텝 직전 상태 + 방금 보낸 목표를 적음
        motor_id = env.robot_interface.robot_spec.joint_name_to_ik_result_idx
        jn = env.robot_interface.ctrl_joint_names
        self.q_order = [jn.index(n) for n in sorted(jn, key=lambda n: motor_id[n])]   # 모터 id 0~8 -> 제어 관절 번호
        self.q_rows = []                                # [물리 스텝 번호, sub, strike_l, strike_r, 관절 9개 × (cmd, sent, q, v, tau)]
        self.q_saved = 0                                # 파일에 이미 쓴 행 수 (이어 쓰기)
        self.new_strikes = ["", ""]                     # 다음 행에 적을 타격 [왼손, 오른손]
        orig_apply = env._apply_action
        def _apply_action():
            sub = env._substep
            orig_apply()
            self.record_substep(sub)
        env._apply_action = _apply_action

    @staticmethod
    def _near(target, actual):
        # 목표를 실제 각도에 가장 가까운 같은 각도로 (±360° 차이 없애기, 보상의 _wrap과 같은 기준)
        d = math.remainder(target - actual, 2 * math.pi)
        return actual + d

    def record(self):
        env, al = self.env, self.al
        step = int(env.steps[0].item())
        if step <= self.prev_step:                      # 리셋됨 -> 직전 에피소드 넘김
            rows, self.rows = self.rows, []
            self.rew_sum = {}
            if self.on_episode_end and len(rows) >= 2:
                self.on_episode_end(rows)
        self.prev_step = step

        q = env.robot_interface.joint_pos()[0]
        q0, q1, q2 = q[al.j_waist].item(), q[al.j_r].item(), q[al.j_l].item()
        pR = env.hit_pos[0, 1, al.target_r[0], :2].tolist()
        pL = env.hit_pos[0, 0, al.target_l[0], :2].tolist()
        w = al.target_waist[0].item()                                        # θ0* (보상 reward.py:137 과 같은 허리 기준)
        # th1 = math.atan2(pR[1] - al.l * math.sin(w), pR[0] - al.l * math.cos(w)) - w
        # th2 = math.atan2(pL[1] + al.l * math.sin(w), pL[0] + al.l * math.cos(w)) - w
        th1 = math.atan2(pR[1] - al.l * math.sin(q0), pR[0] - al.l * math.cos(q0)) - q0
        th2 = math.atan2(pL[1] + al.l * math.sin(q0), pL[0] + al.l * math.cos(q0)) - q0
        waist_tgt = self._near(w, q0)
        ref = getattr(al, "ref_waist", None)
        waist_ref = self._near(ref[0].item(), q0) if ref is not None else float("nan")
        cmd = env.action.target_q[0]                                                # 정책이 명령한 관절 목표 (RL)
        c0, c1, c2 = cmd[al.j_waist].item(), cmd[al.j_r].item(), cmd[al.j_l].item()

        valid = env.hands.valid[0].tolist()
        drum = env.hands.drum[0].tolist()
        t_s = (env.hands.t[0] * self.horizon_s).tolist()
        hit = env.hands.virtual_hits(env.score_matcher, env.steps)[0].any(dim=-1).tolist()                 # [왼손, 오른손] 이번 스텝 가상 타격
        rew = [self.rew_log[k][0].item() if k in self.rew_log else float("nan") for k in REW_KEYS]   # env 0번 보상 항 (없는 키는 nan)
        for k, v in self.rew_log.items():                                    # env 0번 에피소드 합
            if k.startswith(("rew_", "n_")) or k.endswith("_matched_sum"):
                self.rew_sum[k] = self.rew_sum.get(k, 0.0) + v[0].item()

        row = [step * self.dt, waist_tgt, q0, self._near(th1, q1), q1, self._near(th2, q2), q2,
               drum[0] if valid[0] else -1, t_s[0] if valid[0] else float("nan"),
               drum[1] if valid[1] else -1, t_s[1] if valid[1] else float("nan"),
               int(hit[0]), int(hit[1]),
               c0, c1, c2] + rew + [waist_ref]
        self.rows.append(row)

        # if step % self.print_every == 0:
        if self.print_every and step % self.print_every == 0:
            d = math.degrees
            def note(i):
                return f"{self.names[row[i]]} {row[i + 1]:.2f}s" if row[i] >= 0 else "(없음)"
            print(f"{row[0]:5.2f}s | 다음: 왼 {note(7)}, 오른 {note(9)} | 목표/명령/실제 "
                  f"허리 {d(row[1]):+6.1f}/{d(row[13]):+6.1f}/{d(row[2]):+6.1f}° ({d(abs(row[1] - row[2])):4.1f}°) | "
                  f"오른어깨 {d(row[3]):6.1f}/{d(row[14]):6.1f}/{d(row[4]):6.1f}° ({d(abs(row[3] - row[4])):4.1f}°) | "
                  f"왼어깨 {d(row[5]):6.1f}/{d(row[15]):6.1f}/{d(row[6]):6.1f}° ({d(abs(row[5] - row[6])):4.1f}°)")

        if self.on_step:
            self.on_step(step, self.rows)

    def save_csv(self, path, rows):
        # CSV (각도 deg, 시간 s, 보상 항은 그대로 소수 6자리)
        with open(path, "w") as f:
            f.write(",".join(COLS) + "\n")
            for r in rows:
                vals = [r[0]] + [math.degrees(x) for x in r[1:7]] + [self.names[r[7]] if r[7] >= 0 else "", r[8],
                                                                    self.names[r[9]] if r[9] >= 0 else "", r[10], r[11], r[12]] \
                       + [math.degrees(x) for x in r[13:16]] + [f"{x:.6f}" for x in r[16:20]] + [math.degrees(r[20])]
                f.write(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in vals) + "\n")

    def record_substep(self, sub: int):
        # 물리 스텝 sub 직전 상태 (env 0번, 로봇 관절각) + 이 물리 스텝에 보낸 목표
        import torch
        env, ri, d = self.env, self.env.robot_interface, self.env.robot.data
        i = int(env.steps[0].item()) * env.cfg.decimation + sub        # 물리 스텝 번호 (시각 = i × 물리 dt)
        if self.q_rows and i <= self.q_rows[-1][0]:                    # 리셋됨 -> 새 에피소드
            self.q_rows, self.q_saved = [], 0
        vals = torch.stack([env.action.target_q[0],
                            (ri.usd_dir * d.joint_pos_target[:, ri.ctrl_joint_index])[0],
                            env.sim_inputs.joint_pos[0],
                            env.sim_inputs.joint_vel[0],
                            (ri.usd_dir * d.applied_torque[:, ri.ctrl_joint_index])[0]])     # (5, 9) 제어 관절 순서
        strikes, self.new_strikes = self.new_strikes, ["", ""]
        self.q_rows.append([i, sub] + strikes + vals[:, self.q_order].T.flatten().tolist())

    def record_strikes(self, hits, score):
        # 이번 정책 스텝에 스틱이 드럼을 친 순간 (env 0번, 실제 접촉 판정) -> 다음 물리 스텝 행 (= 이 정책 스텝이 끝난 시각) 에 적음
        if hits is None or score is None:
            return
        hp, bp = hits.hit_per_arm[0], hits.bad_per_arm[0]              # (2, M) 윗면 타격, 밑면·옆면 접촉
        dist = (hits.hit_xy[0] - self.env.hit_pos[0, :, :, :2]).norm(dim=-1)   # (2, M) 접촉 순간 스틱 끝 -> 그 손 타격점 xy 거리 [m]
        for a, m in (hp | bp).nonzero().tolist():
            kind = ("matched" if score.matched[0, m] else "wrong" if score.wrong_hit[0, m] else "hit") if hp[a, m] else "bad"
            dist_s = f":{dist[a, m].item():.4f}" if kind == "matched" else ""
            self.new_strikes[a] += ("|" if self.new_strikes[a] else "") + f"{self.names[m]}:{kind}{dist_s}"

    def save_q(self, path, final: bool = False):
        # 물리 스텝 기록을 이어 씀 (열 = Q_COLS). 음표 결과가 정해진 뒤에 쓰려고 최근 0.5초는 다음 저장으로 미룸, final 이면 끝까지
        env, det = self.env, self.env.score_matcher
        D, pdt = env.cfg.decimation, env.physics_dt
        if final and self.q_rows:                                      # 마지막 정책 스텝의 타격은 다음 행이 없어서 마지막 행에
            for a in range(2):
                if self.new_strikes[a]:
                    self.q_rows[-1][2 + a] += ("|" if self.q_rows[-1][2 + a] else "") + self.new_strikes[a]
            self.new_strikes = ["", ""]
        n_end = max(self.q_saved, len(self.q_rows) - (0 if final else round(0.5 / pdt)))
        rows = self.q_rows[self.q_saved:n_end]
        notes = {}                                                     # 물리 스텝 번호 -> [note_l, note_r, note_u]
        if rows:
            step = int(env.steps[0].item())
            k0, k1 = -(-rows[0][0] // D), min(rows[-1][0] // D, det.target.shape[1] - 1)   # 이 행들에 들어오는 음표 스텝 범위
            matched, late = det.matched_target[0, k0:k1 + 1].tolist(), det.win_late[0, k0:k1 + 1].tolist()
            owner = det.target_arm[0, k0:k1 + 1].tolist()
            for j, m in det.target[0, k0:k1 + 1].nonzero().tolist():
                res = "hit" if matched[j][m] else ("miss" if k0 + j + late[j][m] < step else "pending")
                cell = notes.setdefault((k0 + j) * D, ["", "", ""])
                a = owner[j][m]                                        # 0 왼손 / 1 오른손 / -1 담당 없음 (= 마지막 칸)
                cell[a] += ("|" if cell[a] else "") + f"{self.names[m]}:{res}"
        with open(path, "a" if self.q_saved else "w") as f:
            if not self.q_saved:
                f.write(",".join(Q_COLS) + "\n")
            for r in rows:
                f.write(",".join([f"{r[0] * pdt:.4f}", str(r[1]), r[2], r[3]] + notes.get(r[0], ["", "", ""])
                                 + [f"{x:.5f}" for x in r[4:]]) + "\n")
        self.q_saved = n_end

    def summary(self, rows, label: str):
        # 평균 |오차| 전체, 치기 직전(가장 가까운 음표까지 0.1초 이하)
        def err(i):
            return [math.degrees(abs(r[i] - r[i + 1])) for r in rows]
        near = [min([x for x in (r[8], r[10]) if not math.isnan(x)], default=99.0) <= 0.1 for r in rows]
        def mean(v, mask=None):
            v = v if mask is None else [x for x, m in zip(v, mask) if m]
            return sum(v) / len(v) if v else float("nan")
        e_w, e_r, e_l = err(1), err(3), err(5)
        print(f"\n[{self.tag}] {label}  평균 |오차|            허리 {mean(e_w):5.1f}°  오른어깨 {mean(e_r):5.1f}°  왼어깨 {mean(e_l):5.1f}°")
        print(f"[{self.tag}] {' ' * len(label)}  치기 직전(0.1초 안)    허리 {mean(e_w, near):5.1f}°  오른어깨 {mean(e_r, near):5.1f}°  왼어깨 {mean(e_l, near):5.1f}°")

    def reward_summary(self):
        # 에피소드 합 (env 0번, 지금 reward.py 로 계산한 값 = 학습 때 rewards_shaper 곱하기 전): 타격 수, 맞힌 타격 평균, 보상 항별 합
        s = self.rew_sum
        def g(k):
            return s.get(k, float("nan"))
        m, mi = g("n_matched"), g("n_missed")
        n = max(m, 1.0)
        lines = [f"음표 {m + mi:.0f}개: 맞힘 {m:.0f}, 놓침 {mi:.0f} (성공률 {100 * m / max(m + mi, 1.0):.1f}%), 잘못 침 {g('n_wrong'):.0f}, "
                 f"밑면·옆면 {g('n_bad'):.0f}, 얹어 둠 {g('n_press'):.0f} (손·드럼 쌍 × 스텝), 자기 충돌 {g('n_self'):.0f} 스텝",
                 f"맞힌 타격 평균: 내려치는 속도 {g('v_matched_sum') / n:.2f} m/s, 손목 각속도 {g('w_matched_sum') / n:.2f} rad/s, "
                 f"손목 내려친 폭 {g('drop_deg_matched_sum') / n:.1f}° (목표 폭 대비 {g('drop_ratio_matched_sum') / n:.2f}배)",
                 "보상 합 (에피소드):"]
        lines += [f"    {k[4:]:<12} {v:+9.3f}" for k, v in s.items() if k.startswith("rew_")]
        return lines


Recorder = globals().get("wrap_recorder", lambda cls: cls)(SongRecorder)   # play_drumsolo_hits.py 가 run_path(init_globals=) 로 넘긴 함수가 있으면 그걸로 감쌈


def _apply_compat(cfg):
    # 관측 105로 학습한 예전 모델: 다음 타격 3개, 정렬 오차 칸 없음 (old0은 쉬는 손 드럼 칸 0도). 이 프로세스 안에서만 바꿔 끼움
    from dataclasses import dataclass
    import drum_robot.tasks.drumrobot.drumrobot_env as env_mod

    @dataclass
    class _RDSCfgOld(env_mod.RDSCfg):
        num_hits: int = 3                                           # 관측과 플래너 모두 다음 타격 3개

    env_mod.RDSCfg = _RDSCfgOld
    cfg.observation_space = 105                                     # 정책 입력 크기 = 체크포인트

    cls = env_mod.DrumRobotEnv
    orig_init_obs, orig_pack = cls._init_obs, cls._normalize_and_pack_obs

    def _init_obs_old(self):
        self.cfg.observation_space += 3                             # 원래 크기 검사가 정렬 오차 3칸까지 세므로 잠깐 맞춰 줌
        try:
            orig_init_obs(self)
        finally:
            self.cfg.observation_space -= 3
        self.obs_dim_align = 0

    def _pack_old(self, **kw):
        kw["align_err"] = kw["align_err"][:, :0]                    # 정렬 오차 칸 빼기
        if COMPAT == "old0":                                        # 관측 수정 전: 쉬는 손의 드럼 칸 = 0
            arm_next = kw["arm_next"].clone()
            arm_next[..., :-1] *= self.hands.valid[..., None]
            kw["arm_next"] = arm_next
        return orig_pack(self, **kw)

    cls._init_obs, cls._normalize_and_pack_obs = _init_obs_old, _pack_old


# def _apply_compat_old2(cfg):
#     # 관측 85로 학습한 모델: θ0* 진행률 칸 없음 (나머지 순서는 같음). 이 프로세스 안에서만 바꿔 끼움
#     import drum_robot.tasks.drumrobot.drumrobot_env as env_mod

#     cfg.observation_space = 85                                      # 정책 입력 크기 = 체크포인트

#     cls = env_mod.DrumRobotEnv
#     orig_init_obs, orig_pack = cls._init_obs, cls._normalize_and_pack_obs

#     def _init_obs_old(self):
#         self.cfg.observation_space += 1                             # 원래 크기 검사가 진행률 1칸까지 세므로 잠깐 맞춰 줌
#         try:
#             orig_init_obs(self)
#         finally:
#             self.cfg.observation_space -= 1
#         self.obs_dim_waist_phase = 0

#     def _pack_old(self, **kw):
#         kw["waist_phase"] = kw["waist_phase"][:, :0]                # 진행률 칸 빼기
#         return orig_pack(self, **kw)

#     cls._init_obs, cls._normalize_and_pack_obs = _init_obs_old, _pack_old


def _apply_jerk_ref(u):
    # 재생할 때만: 관측 θ0* 칸에 최소 저크 θ0_d. τ = clip(s / D, 0, 1), θ0_d = θ_from + (θ0* - θ_from)·(10τ³ - 15τ⁴ + 6τ⁵)
    import torch
    al = u.align_cmd
    al.ref_waist = al.target_waist.clone()                          # θ0_d
    al.ref_from = al.target_waist.clone()                           # θ_from: θ0*가 바뀐 순간의 θ0_d
    orig_compute, orig_reset, orig_pack = al.update, al.reset, u.obs_builder.pack

    def compute(*args, **kwargs):
        out = orig_compute(*args, **kwargs)
        al.ref_from = torch.where(al.waist_s == 0, al.ref_waist, al.ref_from)   # θ0*가 바뀐 스텝 (s = 0)
        tau = (al.waist_s / al.waist_D).clamp(0.0, 1.0)
        al.ref_waist = al.ref_from + (al.target_waist - al.ref_from) * tau ** 3 * (10 - 15 * tau + 6 * tau ** 2)
        return out

    def reset(env_ids, *args, **kwargs):
        orig_reset(env_ids, *args, **kwargs)
        al.ref_waist[env_ids] = al.target_waist[env_ids]             # 시작: θ0_d = θ0*
        al.ref_from[env_ids] = al.target_waist[env_ids]

    def pack(**kw):
        kw["waist_ref"] = al.ref_waist                                 # θ0* 대신 θ0_d (정규화는 pack 에서)
        return orig_pack(**kw)

    al.update, al.reset, u.obs_builder.pack = compute, reset, pack


def _shrink_midi_dataset():
    # 재생은 MIDI 마디를 안 씀 (env 1개라 int(1 × score_ratio) = 0, 악보 = 곡). 그런데 env 생성 때 MIDI 마디 전체 × 에피소드 길이
    # 텐서를 GPU에 만들어서 긴 곡(--slow 3 이상)은 메모리 부족 -> 이 프로세스 안에서만 MIDI 파일 하나로 만듦 (레포 파일은 그대로)
    from drum_robot.tasks.drumrobot.components.midi_score_bank import MidiScoreBank

    orig_build = MidiScoreBank._build_rds_dataset

    def _build_one(self, midi_files):
        for f in midi_files:                                         # 쓸 수 있는 마디가 나오는 첫 파일
            try:
                return orig_build(self, [f])
            except RuntimeError:
                continue
        return orig_build(self, midi_files)

    MidiScoreBank._build_rds_dataset = _build_one


def _patched_make(*args, **kwargs):
    import torch

    if IS_MIDI:
        load_song(kwargs["cfg"])
    kwargs["cfg"].episode_length_s = SONG_LEN                        # 악보·판정 표·플래너 버퍼가 이 길이로 만들어짐
    _shrink_midi_dataset()
    # if COMPAT == "old2":
    #     _apply_compat_old2(kwargs["cfg"])
    # elif COMPAT != "none":
    #     _apply_compat(kwargs["cfg"])
    if COMPAT != "none":
        _apply_compat(kwargs["cfg"])
    if _args.waist_gain:                                             # 재생할 때만 허리 게인 바꿈 (레포 cfg는 그대로)
        kp, kd, arm = (float(x) for x in _args.waist_gain.split(","))
        acts = kwargs["cfg"].drum_scene.robot.actuators
        acts["waist"] = acts["waist"].replace(stiffness=kp, damping=kd, armature=arm)
    kwargs["cfg"].randomization.drum_noise_scale = 0.0               # 조건 고정: 드럼 위치 노이즈 0
    env = _make(*args, **kwargs)
    u = env.unwrapped
    jw = u.robot.find_joints("waist_joint")[0][0]
    bw = u.robot.find_bodies("waist")[0][0]
    waist_info = (f"Kp {u.robot.data.joint_stiffness[0, jw].item():g}, Kd {u.robot.data.joint_damping[0, jw].item():g}, "
                  f"armature {u.robot.data.joint_armature[0, jw].item():g}, waist link izz {u.robot.root_physx_view.get_inertias()[0, bw, 8].item():g}")
    print(f"[play_song] 허리: {waist_info}")
    if not FREEZE:
        u.action.frozen_ids = []                                            # 관절을 풀고 학습한 모델: 환경의 관절 고정 해제
    T, M, dt = u.episode_length_step, u.drum_pos.shape[1], u.step_dt

    # 곡 -> 시뮬 악보 (T, M): 리셋 때 무작위 악보 대신 이 곡
    song = torch.zeros((T, M), dtype=torch.int64, device=u.device)
    for i, (t, drums) in enumerate(EVENTS):
        s = round(t / dt)
        if s >= T - u.score_matcher.max_window:
            raise SystemExit(f"곡 시각이 에피소드 끝을 넘음: {t:.3f}s")
        for d in drums:
            song[s, d] = max(int(song[s, d]), GRADES[i][d])         # 악보 값 = 세기 1~7 (54: 관측·판정이 이 값을 세기로 씀)
    over = (song > 0).sum(dim=-1) > 2                                # 한 스텝에 드럼 3개 이상 (MIDI): 손이 2개라 센 것 2개만 남김
    if over.any():
        keep = song[over].topk(2, dim=-1)
        n_drop = int((song[over] > 0).sum()) - 2 * int(over.sum())
        song[over] = torch.zeros_like(song[over]).scatter(1, keep.indices, keep.values)
        print(f"[play_song] 한 순간에 드럼 3개 이상인 곳 {int(over.sum())}군데: 센 것 2개만 남기고 음표 {n_drop}개 버림")
    u.rds.set_fixed_score(song)

    # 조건 고정: 시작 자세 = 스네어·스네어 쌍 (관절 노이즈 0)
    ri = u.robot_initializer
    k = [tuple(p) for p in ri.cfg.drum_pairs].index(START_PAIR)         # hydra 가 cfg 의 tuple 을 list 로 바꿔서 tuple 로 비교
    ri.reset_init_pos = lambda env_ids: (ri.pos_angle[k].expand(len(env_ids), -1).clone(),
                                         ri.pair_drum_idx[k].expand(len(env_ids), -1).clone())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[play_song] 저장: {OUT_CSV}")
    save_every = max(1, round(_args.save_s / dt))

    def finish(rows):
        rec.save_csv(OUT_CSV, rows)
        rec.save_q(OUT_Q, final=True)
        with open(OUT_TXT, "w") as f:
            f.write(f"checkpoint: {CKPT}\n")
            f.write(f"song: {SONG}\nslow: {SLOW:g}\nbpm: {BPM:g}\nlength_s: {SONG_LEN:.3f}\nevents: {len(EVENTS)}\n")
            f.write(f"drum_noise: 0\nstart_pair: {START_PAIR}\njoint_noise: 0\nhand_assignment: planner (악보 R/L 안 씀)\n")
            f.write(f"waist: {waist_info}\n")
            f.write(f"recorded: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            for line in rec.reward_summary():
                f.write(line + "\n")
        # rec.summary(rows, SONG.stem)
        print(f"\n[play_song] {SONG.stem} 결과")
        for line in rec.reward_summary():
            print(f"[play_song] {line}")
        print(f"[play_song] 곡 끝: {OUT_CSV}")
        print(f"[play_song] 그래프: python3 drum_robot/scripts/tests/plot_q.py {OUT_Q}")
        sys.stdout.flush()
        os._exit(0)                                                  # 시뮬레이션 바로 종료 (CSV는 이미 저장됨)

    def on_step(step, rows):
        if step >= T - 1:                                            # 에피소드 마지막 스텝 = 곡 끝
            finish(rows)
        elif step % save_every == 0:                                 # 1초마다 덮어쓰기 (중간에 창을 닫아도 남음)
            rec.save_csv(OUT_CSV, rows)
            rec.save_q(OUT_Q)

    if _args.waist_ref == "jerk":
        _apply_jerk_ref(u)
    rec = Recorder(u, print_s=None, on_step=on_step, tag="play_song")     # 중간 각도 출력 없음 (곡 끝에 보상·성공만)
    return env


_make = gym.make
gym.make = _patched_make

runpy.run_path(str(PLAY), run_name="__main__")

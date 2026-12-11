"""
[확인용 임시 스크립트] DrumSolo.txt 재생 + 타격 시점 기록 (play_drumsolo.py 와 같이 재생하고 csv 두 개를 더 저장)

저장 (play_song 저장 이름 옆에, 1초마다 덮어쓰기 + 곡 끝)
    <이름>_strikes.csv : 스틱이 드럼을 친 순간마다 한 줄 (env 0번)
        t [s], arm (L/R), drum, kind (matched 맞힘 / wrong 잘못 침 / bad 밑면·옆면 / hit 그 밖), wrong_arm (담당 아닌 손 1),
        time_err [s] (맞힘만, + 늦음), note_t [s] (맞힌 음표 시각)
    <이름>_notes.csv   : 악보 음표마다 한 줄
        note_t [s], drum, grade (세기), owner (최종 담당 손 L/R), result (hit / miss / pending 아직 판정 전),
        hit_t [s], time_err [s], strike_arm (맞힌 손), first_assign_t [s] (담당 손이 처음 정해진 시각),
        last_change_t [s] (담당 손이 마지막으로 정해지거나 바뀐 시각), n_changes (담당 손이 바뀐 횟수)
    <이름>_self.csv    : 자기 충돌 쌍마다 한 줄 (env 0번, 닿아 있는 스텝마다, 같은 쌍은 스텝당 한 번)
        t [s], link_a, link_b (닿은 두 링크, 이름순), kind (arm_arm 팔끼리 / arm_body 팔–몸통 / same_arm 같은 팔),
        force_N (그 스텝 물리 스텝 중 최대 접촉 힘 [N], 0.001 N 넘으면 접촉 = 환경 자기 충돌 판정과 같음)
    <이름>_arms.csv    : 스텝마다 손별 한 줄 (env 0번, 보상 계산에 들어간 값 그대로)
        t [s], arm (L/R), next_drum, next_s [s] (그 손 다음 음표와 남은 시간), next_done (이미 맞힘 1),
        tip_x, tip_y, tip_z [m] (스틱 끝, env 좌표), dxy, dz [m] (다음 음표 드럼의 그 손 타격점까지 수평 거리, 판 윗면 위 높이),
        touch_drum, touch_s [s] (스텝 끝에 닿아 있는 드럼과 이어진 접촉 시간), press (얹어 두기 비율 합),
        q_waist, q_yaw, q_pitch, q_elbow, q_wrist [deg] (허리, 그 팔 어깨 1·어깨 2·팔꿈치·손목), a_yaw ~ a_wrist (행동 -1 ~ 1),
        self_arm_arm, self_arm_body, self_same_arm (자기 충돌 0/1)
    <이름>_hitpos.csv  : 손별·드럼별 타격점 [m] (env 좌표, z = 판 윗면)
    곡 끝 요약에 자기 충돌 종류별 스텝 수, 쌍별 스텝 수·처음 시각·최대 힘도 출력
play_song.py 는 그대로 (이 프로세스 안에서만 기록 클래스 SongRecorder 위에 HitRecorder 를 얹음). 기존 csv·txt 도 그대로 저장됨

실행 (레포 루트에서)
    ~/RL_workspace/IsaacLab/isaaclab.sh -p drum_robot/scripts/tests/play_drumsolo_hits.py \
        --task=DrumRobot-drum_robot-Direct-v0 --num_envs=1 --checkpoint <.../checkpoints/best_agent.pt>
"""

import math
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

NAN = float("nan")
ARM_COLS = ["t", "arm", "next_drum", "next_s", "next_done", "tip_x", "tip_y", "tip_z", "dxy", "dz", "touch_drum", "touch_s", "press",
            "q_waist", "q_yaw", "q_pitch", "q_elbow", "q_wrist", "a_yaw", "a_pitch", "a_elbow", "a_wrist",
            "self_arm_arm", "self_arm_body", "self_same_arm"]


class HitRecorder:
    # play_song.py 의 SongRecorder 위에 얹는 부분 (맨 아래에서 합침: super() = SongRecorder)
    def __init__(self, env, *args, **kwargs):
        super().__init__(env, *args, **kwargs)
        arm, body = env.cfg.drum_scene.self_contact_arm, env.cfg.drum_scene.self_contact_body
        self.self_arm = arm                                                 # 자기 충돌 센서 팔 부위 8개 (env.self_contacts 순서)
        self.self_filt = [[b for b in body + arm if b != a] for a in arm]  # 센서마다 상대 부위 11개 (env._setup_scene 과 같은 순서)
        jn = env.robot_interface.ctrl_joint_names
        self.j_waist = jn.index("waist_joint")
        self.arm_joint = [[jn.index(f"{s}_{p}") for p in ("shoulder_1", "shoulder_2", "elbow", "wrist")] for s in ("left", "right")]   # 손별 관절 4개 [왼손, 오른손]
        self._hit_reset()
        self._hit_printed = False
        inner = env.reward_computer.compute                     # SongRecorder 가 이미 감싼 compute
        def compute(*a, **kw):
            out = inner(*a, **kw)
            self._hit_step(kw.get("hits"), kw.get("score"))
            self._arm_step(kw)
            return out
        env.reward_computer.compute = compute

    def _hit_reset(self):
        import torch
        det = self.env.score_matcher
        T, M = det.target.shape[1], det.target.shape[2]
        dev = det.target.device
        self.h_step = -1
        self.strikes = []                                       # (t, 손, 드럼, 판정, 담당 아닌 손, 시간 오차, 음표 시각)
        self.note_hit = {}                                      # (음표 스텝 k, 드럼 m) -> (친 시각, 시간 오차, 친 손)
        self.prev_matched = torch.zeros((T, M), dtype=torch.bool, device=dev)
        self.prev_arm = torch.full((T, M), -1, dtype=torch.int8, device=dev)
        self.first_assign = torch.full((T, M), -1, dtype=torch.long, device=dev)
        self.last_change = torch.full((T, M), -1, dtype=torch.long, device=dev)
        self.n_change = torch.zeros((T, M), dtype=torch.long, device=dev)
        self.self_rows = []                                     # (t, 링크 a, 링크 b, 종류, 최대 힘 [N]) 자기 충돌 쌍
        self.arm_rows = []                                      # ARM_COLS 순서, 스텝마다 손별 한 줄

    def _arm_step(self, kw):
        # 손별 한 줄 (env 0번): 다음 음표, 스틱 끝, 닿아 있는 드럼, 관절각·행동, 자기 충돌
        t = self.h_step * self.dt
        tip, hp = kw["tip_pos"][0], kw["hit_pos"][0]                        # (2, 3), (2, M, 3)
        drum, valid, done = kw["arm_drum"][0].tolist(), kw["arm_valid"][0].tolist(), kw["arm_matched"][0].tolist()
        t_s = (kw["arm_t"][0] * self.horizon_s).tolist()
        ct = self.env.stick_hit.contact_time[0]                             # (2, M) 지금 이어지고 있는 접촉 시간 [s]
        press = kw["hits"].press[0].sum(dim=-1).tolist()
        q, act = kw["joint_pos"][0].rad2deg().tolist(), kw["actions"][0].tolist()
        sc = [int(x) for x in kw["self_contact"][0].tolist()]
        for a in range(2):
            d = (tip[a] - hp[a, drum[a]]).tolist() if valid[a] else [NAN] * 3
            ts, m = ct[a].max(dim=0)
            j = self.arm_joint[a]
            self.arm_rows.append([t, "LR"[a], self.names[drum[a]] if valid[a] else "", t_s[a] if valid[a] else NAN, int(done[a])]
                                 + tip[a].tolist()
                                 + [math.hypot(d[0], d[1]), d[2], self.names[m.item()] if ts.item() > 0 else "", ts.item(), press[a], q[self.j_waist]]
                                 + [q[i] for i in j] + [act[i] for i in j] + sc)

    def _self_step(self, t):
        # 이번 스텝 자기 충돌 쌍 (env 0번): 환경과 같은 판정 (이번 정책 스텝의 물리 스텝 중 힘 > 1e-3 N)
        env = self.env
        kinds = ("arm_arm", "arm_body", "same_arm")
        seen = set()
        for i, (a, s) in enumerate(zip(self.self_arm, env.self_contacts)):
            f = s.data.force_matrix_w_history[0, :, 0].norm(dim=-1).amax(dim=0)     # (11,) 상대 부위별 최대 힘 [N]
            for j in (f > 1e-3).nonzero().flatten().tolist():
                key = tuple(sorted((a, self.self_filt[i][j])))                       # 팔끼리는 양쪽 센서에 다 잡혀서 한 번만
                if key in seen:
                    continue
                seen.add(key)
                self.self_rows.append((t, key[0], key[1], kinds[int(env.self_kind[i, j].item())], f[j].item()))

    def _hit_step(self, hits, score):
        import torch
        env, det = self.env, self.env.score_matcher
        step = int(env.steps[0].item())
        if step <= self.h_step:                                 # 리셋됨 -> 새 에피소드
            self._hit_reset()
        self.h_step = step
        t = step * self.dt
        self._self_step(t)

        # 담당 손 이력: 플래너가 매 스텝 다시 배정 (확정 전엔 바뀔 수 있음)
        arm_now = det.target_arm[0, :-1]                        # (T, M) 0 왼손 / 1 오른손 / -1 미배정
        new = (self.prev_arm < 0) & (arm_now >= 0)
        flip = (self.prev_arm >= 0) & (arm_now >= 0) & (arm_now != self.prev_arm)
        self.first_assign = torch.where(new & (self.first_assign < 0), torch.full_like(self.first_assign, step), self.first_assign)
        self.last_change = torch.where(new | flip, torch.full_like(self.last_change, step), self.last_change)
        self.n_change += flip.long()
        self.prev_arm = arm_now.clone()
        if hits is None:
            return

        # 이번 스텝 새로 맞힌 음표 (판정 표에서 바로)
        mt = det.matched_target[0]
        newm = mt & ~self.prev_matched
        self.prev_matched = mt.clone()
        note_t = {}
        for k, m in newm.nonzero().tolist():
            arms = "".join(a for a, f in zip("LR", hits.hit_per_arm[0, :, m].tolist()) if f)
            self.note_hit[(k, m)] = (t, score.time_error[0, m].item(), arms)
            note_t[m] = k * self.dt

        # 이번 스텝 친 순간 (손·드럼별)
        hp, bp = hits.hit_per_arm[0], hits.bad_per_arm[0]
        for a, m in (hp | bp).nonzero().tolist():
            if hp[a, m]:
                kind = "matched" if score.matched[0, m] else ("wrong" if score.wrong_hit[0, m] else "hit")
            else:
                kind = "bad"
            te = score.time_error[0, m].item() if kind == "matched" else NAN
            self.strikes.append((t, "LR"[a], self.names[m], kind, int(score.wrong_arm[0, m].item()), te, note_t.get(m, NAN)))

    def save_csv(self, path, rows):
        super().save_csv(path, rows)
        path = Path(path)
        det, dt, step = self.env.score_matcher, self.dt, self.h_step
        tgt, late, grade = det.target[0], det.win_late[0], self.env.rds.get_rds()[0]   # 악보 값 = 세기 1~7

        def f4(x):
            return f"{x:.4f}"

        notes = path.with_name(path.stem + "_notes.csv")
        with open(notes, "w") as f:
            f.write("note_t,drum,grade,owner,result,hit_t,time_err,strike_arm,first_assign_t,last_change_t,n_changes\n")
            for k, m in tgt.nonzero().tolist():
                own = int(self.prev_arm[k, m].item())
                if (k, m) in self.note_hit:
                    res, (ht, te, sa) = "hit", self.note_hit[(k, m)]
                else:
                    res = "miss" if k + late[k, m].item() < step else "pending"
                    ht, te, sa = NAN, NAN, ""
                fa, lc = int(self.first_assign[k, m].item()), int(self.last_change[k, m].item())
                f.write(",".join([f4(k * dt), self.names[m], str(int(grade[k, m].item())), "LR"[own] if own >= 0 else "-", res,
                                  f4(ht), f4(te), sa, f4(fa * dt) if fa >= 0 else "nan", f4(lc * dt) if lc >= 0 else "nan",
                                  str(int(self.n_change[k, m].item()))]) + "\n")

        strikes = path.with_name(path.stem + "_strikes.csv")
        with open(strikes, "w") as f:
            f.write("t,arm,drum,kind,wrong_arm,time_err,note_t\n")
            for t, a, d, kind, wa, te, nt in self.strikes:
                f.write(",".join([f4(t), a, d, kind, str(wa), f4(te), f4(nt)]) + "\n")

        selfp = path.with_name(path.stem + "_self.csv")
        with open(selfp, "w") as f:
            f.write("t,link_a,link_b,kind,force_N\n")
            for t, a, b, kind, fn in self.self_rows:
                f.write(",".join([f4(t), a, b, kind, f"{fn:.4f}"]) + "\n")

        arms = path.with_name(path.stem + "_arms.csv")
        with open(arms, "w") as f:
            f.write(",".join(ARM_COLS) + "\n")
            for r in self.arm_rows:
                f.write(",".join(f4(v) if isinstance(v, float) else str(v) for v in r) + "\n")

        hitpos = path.with_name(path.stem + "_hitpos.csv")
        with open(hitpos, "w") as f:
            f.write("arm,drum,x,y,z\n")
            for a in range(2):
                for m, n in enumerate(self.names):
                    f.write(",".join(["LR"[a], n] + [f4(v) for v in self.env.hit_pos[0, a, m].tolist()]) + "\n")

        if not self._hit_printed:
            print(f"[play_drumsolo_hits] 타격 기록: {notes.name}, {strikes.name}, {selfp.name}, {arms.name}, {hitpos.name}")
            self._hit_printed = True

    def reward_summary(self):
        # 기존 요약 + 자기 충돌 종류별·쌍별 (env 0번, 스텝 수)
        lines = super().reward_summary()
        kinds = {"arm_arm": "팔끼리", "arm_body": "팔–몸통", "same_arm": "같은 팔"}
        n_any = len({r[0] for r in self.self_rows})
        n_kind = {k: len({r[0] for r in self.self_rows if r[3] == k}) for k in kinds}
        lines.append(f"자기 충돌 스텝: 전체 {n_any} = " + ", ".join(f"{v} {n_kind[k]}" for k, v in kinds.items()) + " (한 스텝에 여러 종류면 각각 셈)")
        pairs = {}
        for t, a, b, k, fn in self.self_rows:
            pairs.setdefault((a, b, k), []).append((t, fn))
        for (a, b, k), v in sorted(pairs.items(), key=lambda x: -len(x[1])):
            lines.append(f"    {a} – {b} ({kinds[k]}): {len(v)} 스텝, 처음 {v[0][0]:.2f}s, 마지막 {v[-1][0]:.2f}s, 최대 힘 {max(x[1] for x in v):.2f} N")
        return lines


sys.argv = [str(HERE / "play_song.py"), f"--song={HERE.parents[1] / 'RDS' / 'DrumSolo.txt'}"] + sys.argv[1:]
runpy.run_path(str(HERE / "play_song.py"), run_name="__main__",
               init_globals={"wrap_recorder": lambda base: type("HitSongRecorder", (HitRecorder, base), {})})   # play_song.py 가 이 함수로 기록 클래스를 감쌈

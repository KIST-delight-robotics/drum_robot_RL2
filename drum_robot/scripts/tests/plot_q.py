#!/usr/bin/env python3
"""sim 재생 기록 <이름>_q.csv 를 matplotlib 창 11개로 띄운다. 확대·이동은 툴바.
실기 plots/plot_q.py 와 같은 창·선·색에, sim 에서만 알 수 있는 실제 타격을 더 그린다.

    python3 drum_robot/scripts/tests/plot_q.py                  # logs/play_song 의 가장 최근 *_q.csv
    python3 drum_robot/scripts/tests/plot_q.py <..._q.csv>

기록 : play_song.py (MIDI), play_drumsolo.py, play_snare0.py 가 곡마다 저장 (열 설명은 play_song.py 의 Q_COLS)
       물리 스텝마다 1행 (5 ms), sub = 0 인 행이 정책이 새 명령을 낸 스텝 (15 ms)

창
    전체 창 1개 : q0~q8 을 3x3 칸에. 처음은 위치 [deg]. v 키를 누르면 토크로 바뀌고 다시 누르면 위치로 돌아온다
                  (v 키는 전체 창을 클릭해 포커스를 준 뒤에 듣는다).
    관절 창 9개 : q0 ~ q8 하나씩. 위에서부터 위치 / 속도 / 토크, 시간축 공유.
    q 번호 = 모터 id (실기 policy.csv 의 q_cmd_N 과 같은 순서).
    거리 창 1개 : 음표를 맞힌 타격 (matched) 마다 접촉 순간 스틱 끝 -> 그 손 타격점 xy 거리 [cm]. 위 왼손 / 아래 오른손, 색 = 드럼.
                  거리가 안 적힌 예전 _q.csv 면 띄우지 않는다.

선
    위치 [deg]
        sent     (속 빈 원, 물리 스텝마다)  : 그 물리 스텝에 PD 로 보낸 목표 (명령 해상도·지연 적용 뒤)
        measured (초록 선+점, 물리 스텝마다) : sim 의 실제 관절각 (엔코더 해상도 없음)
    속도 [deg/s] : sim 관절 속도
    토크 [N·m]   : Isaac Lab 이 계산한 PD 토크 (관절측, 토크 제한 적용 뒤). 직전 물리 스텝에 걸린 값

타격 표식 (측정 각도 선 위에 찍음. 그 관절이 속한 팔 것만, 허리 q0 는 양손 모두)
    파란 ▼ = 음표를 맞힌 타격 (matched) : 스틱이 실제로 드럼에 닿은 순간 (시각은 정책 스텝 단위 15 ms)
    빨간 X = 놓친 음표 (miss)           : 쳤어야 할 악보 시각. 담당 손이 없는 음표는 모든 관절에
    회색 ▼ = 그 밖의 윗면 타격 (hit)
    잘못 친 타격 (wrong), 밑면·옆면 접촉 (bad) 은 그리지 않는다 (CSV 와 터미널 요약에는 있음).

주기 세로선 : 확대해서 선 간격이 CYCLE_MIN_PX 픽셀 이상이 되면 나타난다
    빨간 실선 : 정책 발행 (sub = 0 인 행의 시각, 15 ms)
    회색 점선 : 물리 스텝 (모든 행의 시각, 5 ms. 실기는 관절마다 송신 주기가 다르지만 sim 은 모든 관절이 같다)
"""
import sys, os, glob
import numpy as np, pandas as pd, matplotlib
if "MPLBACKEND" not in os.environ:
    try:
        from matplotlib.backends import backend_qtagg  # noqa: F401  Qt 가 있으면 실기 plot_q.py 와 같은 Qt 창
        matplotlib.use("QtAgg")
    except ImportError:
        pass
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

# v 는 matplotlib 기본 단축키 (툴바 "앞으로") 다. 전체 창의 위치/토크 전환에 쓰려고 뺀다.
plt.rcParams["keymap.forward"] = [x for x in plt.rcParams["keymap.forward"] if x != "v"]

NUM_Q = 9                   # q0 ~ q8 = 모터 id 0 ~ 8
NAMES = ["waist_joint", "right_shoulder_1", "left_shoulder_1", "right_shoulder_2", "right_elbow",
         "left_shoulder_2", "left_elbow", "right_wrist", "left_wrist"]        # 모터 id 순서 (specs.py joint_name_to_ik_result_idx)
DRUMS = ["snare", "floor", "mid", "high", "hihat", "ride", "crash_r", "crash_l"]   # 드럼 인덱스 순서 (specs.py Instruments). 거리 창의 드럼 색
CYCLE_MIN_PX = 5            # 주기 세로선은 선 간격이 이 픽셀 이상일 때만 그린다
k = 180/np.pi
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
C_MEAS, C_VEL, C_TAU = "tab:green", "tab:blue", "tab:purple"
STYLE_15 = dict(colors="tab:red", linewidths=1.2, alpha=0.75)                       # 정책 발행
STYLE_SEND = dict(colors="0.4", linewidths=0.8, linestyles=":", alpha=0.9)          # 물리 스텝
STRIKE_STYLE = {"matched": ("v", "royalblue", "strike: matched"), "miss": ("X", "red", "strike: miss"),
                "hit": ("v", "0.45", "strike: other (top)")}


def period_label(x):
    """행 시각 간격의 중앙값을 "5 ms" 꼴로. 주기 숫자는 정해 두지 않고 기록에서 읽는다."""
    return f"{np.median(np.diff(x))*1e3:.0f} ms" if len(x) > 1 else "no rows"


# ---------------------------------------------------------------- 기록 읽기
if len(sys.argv) > 1:
    path = sys.argv[1]
else:
    logs = [f for f in glob.glob(os.path.join(REPO, "logs", "play_song", "*", "*_q.csv")) if os.path.getsize(f) > 0]
    if not logs:
        sys.exit("logs/play_song 에 내용이 있는 *_q.csv 가 없습니다")
    path = max(logs, key=os.path.getmtime)
if not os.path.exists(path) or os.path.getsize(path) == 0:
    sys.exit(f"파일이 없거나 비어 있습니다: {path}")
EVENT_COLS = ["strike_l", "strike_r", "note_l", "note_r", "note_u"]
df = pd.read_csv(path, dtype={c: str for c in EVENT_COLS})
df[EVENT_COLS] = df[EVENT_COLS].fillna("")
if len(df) < 2:
    sys.exit(f"행이 없습니다: {path}")
tm = df.t.to_numpy()                                                    # 물리 스텝 시각, 5 ms
pol = df[df["sub"] == 0]
t = pol.t.to_numpy()                                                    # 정책 발행 시각, 15 ms
PER15, PER5 = period_label(t), period_label(tm)


def events(col):
    """"드럼:종류|드럼:종류" 칸 -> [(시각, 드럼, 종류), ...]"""
    out = []
    for tt, cell in zip(tm, df[col]):
        for item in (cell.split("|") if cell else []):
            drum, kind = item.split(":")[:2]
            out.append((tt, drum, kind))
    return out


def strike_dists(col):
    """맞힌 타격 "드럼:matched:거리" -> [(시각, 드럼, 타격점 거리 m), ...]. 거리가 안 적힌 타격은 뺀다."""
    out = []
    for tt, cell in zip(tm, df[col]):
        for item in (cell.split("|") if cell else []):
            p = item.split(":")
            if len(p) == 3:
                out.append((tt, p[0], float(p[2])))
    return out


STRIKES = {"l": events("strike_l"), "r": events("strike_r")}
DISTS = {"l": strike_dists("strike_l"), "r": strike_dists("strike_r")}
NOTES = {"l": events("note_l"), "r": events("note_r"), "u": events("note_u")}


def joint_events(name):
    """그 관절에 그릴 타격 표식. 팔 관절은 그 팔 것, 허리는 양손. 놓친 음표는 악보 시각에 "miss" 로 넣는다 (담당 손 없는 음표는 모든 관절에)."""
    hands = [h for h in ("l", "r") if name.startswith({"l": "left", "r": "right"}[h])] or ["l", "r"]
    strikes = [(tt, d, kd) for h in hands for tt, d, kd in STRIKES[h]]
    misses = [(tt, d, kd) for h in hands + ["u"] for tt, d, kd in NOTES[h] if kd == "miss"]
    return sorted(strikes + misses)


def cycle_legend():
    return [Line2D([], [], color="tab:red", lw=1.2, label=f"policy publish ({PER15})"),
            Line2D([], [], color="0.4", lw=0.8, ls=":", label=f"physics step ({PER5})")]


def load_joint(mid):
    """관절 하나의 그릴 값 (deg, deg/s, N·m)."""
    return dict(mid=mid, name=NAMES[mid], tm=tm, per=PER5,
                q=df[f"q_{mid}"].to_numpy()*k,                         # 실제 각도 [deg]
                sent=df[f"sent_{mid}"].to_numpy()*k,                   # 보낸 목표 [deg]
                v=df[f"v_{mid}"].to_numpy()*k, v_label=f"sim joint velocity ({PER5})",
                tau=df[f"tau_{mid}"].to_numpy(), tau_name="torque", tau_unit="N·m",
                strikes=joint_events(NAMES[mid]))


def span(*arrays):
    """값 전체가 들어오는 y 범위 (위아래 5 % 여유)."""
    v = np.concatenate([np.asarray(a, float).ravel() for a in arrays])
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return -1.0, 1.0
    lo, hi = float(v.min()), float(v.max())
    pad = 0.05*(hi - lo) or 0.5
    return lo - pad, hi + pad


def add_strike_marks(ax, d):
    """타격 표식: 측정 각도 선 위, 닿은 시각 (miss 는 악보 시각) 에. 그린 선 목록을 돌려준다 (전체 창에서 토크 모드 때 숨기려고)."""
    arts = []
    for kind, (marker, color, _) in STRIKE_STYLE.items():
        xs = np.array([tt for tt, _, kd in d["strikes"] if kd == kind])
        if len(xs):
            arts += ax.plot(xs, np.interp(xs, d["tm"], d["q"]), marker, ms=8, mfc=color, mec="black", mew=0.6, ls="none", zorder=6)
    return arts


def event_legend(d):
    """이 관절에 실제로 있는 타격 종류만 범례에."""
    return [Line2D([], [], marker=m, color=c, mec="black", mew=0.6, ms=7, ls="none", label=f"{lab} ({sum(kd == kind for _, _, kd in d['strikes'])})")
            for kind, (m, c, lab) in STRIKE_STYLE.items() if any(kd == kind for _, _, kd in d["strikes"])]


def add_cycle_lines(fig, axes, sends):
    """주기 세로선. 기록 시각 그대로 긋는다.
        회색 점선 : sends[i] = axes[i] 에 그린 관절의 물리 스텝 시각
        빨간 실선 : t = 정책 발행 시각
    보이는 구간에서 선 간격이 CYCLE_MIN_PX 픽셀 이상일 때만 그린다. 그보다 좁으면 선이 붙어 칸이 통째로 칠해지므로 비워 둔다.
    확대·이동·창 크기 변경 때마다 다시 계산한다."""
    items = []
    for ax, send in zip(axes, sends):
        for xs, style in ((send, STYLE_SEND), (t, STYLE_15)):
            period = float(np.median(np.diff(xs))) if len(xs) > 1 else 0.0
            lc = LineCollection([], transform=ax.get_xaxis_transform(), zorder=1, **style)   # y 는 칸 높이 0~1
            ax.add_collection(lc, autolim=False)
            items.append((ax, xs, period, lc))

    def refresh(*_):
        for ax, xs, period, lc in items:
            lo, hi = ax.get_xlim()
            segs = []
            if period > 0 and hi > lo and period*ax.get_window_extent().width/(hi - lo) >= CYCLE_MIN_PX:
                x = xs[np.searchsorted(xs, lo):np.searchsorted(xs, hi, side="right")]
                segs = np.stack([np.column_stack([x, np.zeros_like(x)]), np.column_stack([x, np.ones_like(x)])], axis=1)
            lc.set_segments(segs)

    for ax in axes:                                                     # sharex 라도 칸마다 건다 (바뀐 칸에서만 신호가 올 수 있다)
        ax.callbacks.connect("xlim_changed", refresh)
    fig.canvas.mpl_connect("resize_event", refresh)
    refresh()


def place(fig, n):
    """창을 계단식으로 놓는다 (제목줄이 서로 가리지 않게). Qt 가 아니거나 창 관리자가 무시하면 그대로 둔다."""
    try:
        fig.canvas.manager.window.move(30 + 26*n, 30 + 26*n)
    except Exception:
        pass


# ---------------------------------------------------------------- 관절 창: 위치 / 속도 / 토크
def joint_window(d, n):
    fig, (ax_q, ax_v, ax_tau) = plt.subplots(3, 1, sharex=True, figsize=(10, 6.5),
                                             gridspec_kw={"height_ratios": [2, 1, 1]})
    mid, per = d["mid"], d["per"]
    fig.canvas.manager.set_window_title(f"q{mid}  {d['name']}")

    ax_q.plot(tm, d["sent"], "o", ms=4, mfc="white", mec="#b34700", mew=0.9, zorder=3, label=f"sent ({per})")
    ax_q.plot(tm, d["q"], ".-", color=C_MEAS, lw=1.2, ms=3, zorder=4, label=f"measured ({per})")
    ax_q.set_ylabel("deg")
    ax_q.set_title(f"q{mid}  {d['name']}   position", fontsize=10)
    lines = ax_q.get_legend_handles_labels()[0]
    add_strike_marks(ax_q, d)
    ax_q.legend(handles=lines + event_legend(d) + cycle_legend(), loc="upper right", fontsize=8)

    ax_v.plot(tm, d["v"], ".-", color=C_VEL, lw=1.0, ms=3, label=d["v_label"])
    ax_v.axhline(0, color="gray", lw=0.8)
    ax_v.set_ylabel("deg/s")
    ax_v.set_title("velocity", fontsize=9)
    ax_v.legend(loc="upper right", fontsize=8)

    name, unit = d["tau_name"], d["tau_unit"]
    ax_tau.plot(tm, d["tau"], ".-", color=C_TAU, lw=1.0, ms=3, label=f"PD torque (sim, {per})")
    ax_tau.axhline(0, color="gray", lw=0.8)
    ax_tau.set_ylabel(unit)
    ax_tau.set_title(f"{name} (joint side)   max |{name}| {np.nanmax(np.abs(d['tau'])):.2f} {unit}", fontsize=9)
    ax_tau.legend(loc="upper right", fontsize=8)
    ax_tau.set_xlabel("t [s]")

    for ax in (ax_q, ax_v, ax_tau):
        ax.grid(alpha=0.3)
    ax_q.set_xlim(tm[0], tm[-1])
    fig.suptitle(f"{os.path.basename(path)}   |   zoom in for cycle lines: red = policy publish {PER15}, "
                 f"gray dotted = physics step {per}", fontsize=9)
    fig.tight_layout()
    add_cycle_lines(fig, (ax_q, ax_v, ax_tau), [tm]*3)
    place(fig, n)


# ---------------------------------------------------------------- 거리 창: 맞힌 타격의 타격점 거리
def dist_window(n):
    fig, axes = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(10, 6))
    fig.canvas.manager.set_window_title("strike distance to hit point  (matched)")
    for ax, h, hand in zip(axes, "lr", ("left", "right")):
        ev = DISTS[h]
        for i, drum in enumerate(DRUMS):
            xs = np.array([tt for tt, dr, _ in ev if dr == drum])
            ys = np.array([x*100 for _, dr, x in ev if dr == drum])
            if len(xs):
                ax.vlines(xs, 0, ys, color=f"C{i}", lw=1.0, alpha=0.6)
                ax.plot(xs, ys, "o", ms=5, color=f"C{i}", mec="black", mew=0.5, label=f"{drum} ({len(xs)})")
        ys = np.array([x*100 for _, _, x in ev])
        stat = f"n {len(ys)}   mean {ys.mean():.1f} cm   max {ys.max():.1f} cm" if len(ys) else "no matched strikes"
        ax.set_title(f"{hand} hand   {stat}", fontsize=10)
        ax.set_ylabel("cm")
        ax.grid(alpha=0.3)
        if len(ys):
            ax.legend(loc="upper right", fontsize=8, ncol=4)
    axes[-1].set_xlabel("t [s]")
    axes[0].set_xlim(tm[0], tm[-1])
    axes[0].set_ylim(0, 130*max(x for h in "lr" for _, _, x in DISTS[h]) or 1.0)   # 위 30 % 는 범례 자리
    fig.suptitle(f"{os.path.basename(path)}   |   matched strikes: stick tip -> that hand's hit point, xy distance at contact", fontsize=9)
    fig.tight_layout()
    place(fig, n)


# ---------------------------------------------------------------- 전체 창: q0~q8, v 키로 위치 <-> 토크
def overview_window(data, n):
    fig, grid = plt.subplots(3, 3, sharex=True, figsize=(13, 7.5))
    axes = list(grid.ravel())
    fig.canvas.manager.set_window_title("ALL  q0-q8   (v: position / torque)")
    pos_art, tau_art, pos_ylim, tau_ylim = [], [], [], []
    for ax, d in zip(axes, data):
        a2, = ax.plot(tm, d["q"], ".-", color=C_MEAS, lw=1.1, ms=2.5, zorder=4, label="measured")
        a3, = ax.plot(tm, d["tau"], ".-", color=C_TAU, lw=1.0, ms=2.5, label="PD torque (sim)", visible=False)
        pos_art.append([a2] + add_strike_marks(ax, d));  pos_ylim.append(span(d["q"]))
        tau_art.append([a3]);                             tau_ylim.append(span(d["tau"]))
        ax.set_title(f"q{d['mid']}  {d['name']}", fontsize=9, loc="left")
        ax.grid(alpha=0.3)
    for ax in axes[-3:]:
        ax.set_xlabel("t [s]")
    axes[0].set_xlim(tm[0], tm[-1])
    state = {"mode": "pos"}
    ev_handles = [Line2D([], [], marker=m, color=c, mec="black", mew=0.6, ms=6, ls="none", label=lab) for m, c, lab in STRIKE_STYLE.values()]

    def show(mode):
        state["mode"] = mode
        pos = mode == "pos"
        for ax, d, pa, ta, yp, yt in zip(axes, data, pos_art, tau_art, pos_ylim, tau_ylim):
            for a in pa: a.set_visible(pos)
            for a in ta: a.set_visible(not pos)
            ax.set_ylim(*(yp if pos else yt))                           # 모드를 바꾸면 y 는 그 값 전체 범위로 (x 확대는 유지)
            ax.set_ylabel("deg" if pos else d["tau_unit"], fontsize=8)
        axes[0].legend(handles=(pos_art if pos else tau_art)[0][:1] + ev_handles + cycle_legend(), loc="upper right", fontsize=7)
        now, other = ("POSITION [deg]", "torque") if pos else ("TORQUE (joint side)", "position")
        fig.suptitle(f"{os.path.basename(path)}   ALL q0-q8   {now}   (press v: {other})   |   zoom in for cycle lines: "
                     f"red = policy publish {PER15}, gray dotted = physics step {PER5}", fontsize=9)

    def on_key(ev):
        if ev.key != "v":
            return
        xl = axes[0].get_xlim()
        show("tau" if state["mode"] == "pos" else "pos")
        tb = fig.canvas.toolbar
        if tb is not None:
            # 툴바의 확대 기록에는 이전 모드의 y 범위가 들어 있다. 지우고 [전체 구간, 지금 보던 구간] 으로 다시 쌓는다
            # (Home = 전체 구간, 지금 모드의 y 범위).
            tb.update()
            axes[0].set_xlim(tm[0], tm[-1]);  tb.push_current()
            axes[0].set_xlim(xl);             tb.push_current()
        fig.canvas.draw_idle()

    show("pos")
    fig.tight_layout()
    add_cycle_lines(fig, axes, [tm]*NUM_Q)
    fig.canvas.mpl_connect("key_press_event", on_key)
    place(fig, n)


data = [load_joint(i) for i in range(NUM_Q)]
for h, lab in (("l", "L"), ("r", "R"), ("u", "?")):                     # 터미널 요약: 손별 음표 결과, 실제 타격 종류
    nt, st = NOTES[h], STRIKES.get(h, [])
    if nt or st:
        print(f"[plot_q] {lab}: notes " + ", ".join(f"{kd} {sum(x[2] == kd for x in nt)}" for kd in ("hit", "miss", "pending"))
              + " | strikes " + ", ".join(f"{kd} {sum(x[2] == kd for x in st)}" for kd in ("matched", "wrong", "hit", "bad")))
for n, d in enumerate(data):
    joint_window(d, n)
if DISTS["l"] or DISTS["r"]:
    dist_window(NUM_Q)
else:
    print("[plot_q] 타격점 거리가 안 적힌 기록입니다 (거리 창 생략)")
overview_window(data, NUM_Q + 1)        # 마지막에 만들어 맨 위에 오게 한다
plt.show()

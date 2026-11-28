"""Madrid 2026, lap 14: the call PACE made, next to what really happened (animated GIF).

    python scripts/madrid_gif.py            # -> paper/figures/madrid_call.gif (+ a still, madrid_call_still.png)

Left, PACE: the live call from the in-lap replay (map_14_NOR_instant.json). Norris boxes on lap 14.
Right, reality: Norris passes the pit entry, the VSC comes 4.6 s later, and Antonelli takes the cheap stop.

Every car is drawn where the position feed puts it. The one thing that did not happen is Norris's pit-lane
run on the left: it follows Antonelli's real pit-lane path and speed from the same lap, from the point where
Antonelli left the racing line. The clip starts 5 s before Stroll slows. No logos and no team colours.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from PIL import Image

from pace_f1.analysis.incidents import TEL, race_samples, track_status
from pace_f1.data.geometry import XY_SCALE
from pace_f1.review.instant import commit_point
from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT, SILVER_DIR

YEAR, RND, CAR, RIVAL, CULPRIT = 2026, 14, "NOR", "ANT", "STR"
OUT = PROJECT_ROOT / "paper" / "figures"
INSTANT = ARTIFACT_DIR / "review" / "2026_top10" / f"map_{RND}_{CAR}_instant.json"
HINDSIGHT = ARTIFACT_DIR / "review" / "2026_top10" / f"map_{RND}_{CAR}_hindsight.json"

# ---------------------------------------------------------------- style (dark: a clip, not a page)
BG, PANEL, TRACK, PITLANE = "#0E1116", "#151A21", "#3A424E", "#2A313B"
INK, MUTED, FAINT = "#F2F4F7", "#9AA3AF", "#5C6573"
PACE, TEAM = "#22C1AC", "#8A8F98"                 # PACE teal, one step lighter for a dark surface
FLAG, FLAG_INK = "#FFE27A", "#3A2E00"
HAZARD = "#FF7A45"
TYRE = {"MEDIUM": "#F2C200", "HARD": "#F4F4F4"}
CAR_DOT = "#6E7785"
FPS = 15

_BAHN = "C:/Windows/Fonts/bahnschrift.ttf"
try:
    font_manager.fontManager.addfont(_BAHN)
    NUM = "Bahnschrift"
except Exception:                                   # any condensed sans will do
    NUM = "DejaVu Sans"
import logging

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # Bahnschrift ships one weight
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "figure.facecolor": BG})


def rot(xy: np.ndarray) -> np.ndarray:
    """Turn the circuit a quarter so it lies landscape in the panels."""
    xy = np.asarray(xy, float)
    return np.stack([xy[..., 1], -xy[..., 0]], axis=-1)


def ease(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


# ---------------------------------------------------------------- data
def load():
    inst = json.loads(INSTANT.read_text(encoding="utf-8"))
    best = json.loads(HINDSIGHT.read_text(encoding="utf-8"))["best"]
    onset, call = float(inst["onset_s"]), float(inst["first_firm"]["t_s"])
    S, cl = race_samples(YEAR, RND)
    commit = commit_point(YEAR, RND, cl.length)
    st = track_status(YEAR, RND)
    vsc = float(st[(st.t_s > onset) & (st.status == "6")].t_s.iloc[0])
    t0, t1 = onset - 5.0, onset + 61.0

    pos = pd.read_parquet(TEL / f"pos_{YEAR}_{RND:02d}.parquet")
    pos = pos[pos.t_s.between(t0 - 20, t1 + 60)].sort_values("t_s")
    tracks = {}
    for d, p in pos.groupby("driver_id"):
        xy = p[["x", "y"]].to_numpy(float) * XY_SCALE
        w = p.t_s.between(t0, t1).to_numpy()
        if d != CULPRIT and np.ptp(xy[w], axis=0).max() < 1.0:   # parked before the clip: not in the race
            continue
        tracks[d] = (p.t_s.to_numpy(), xy)

    # where Antonelli left the racing line, and when Norris reached the same place
    ta, xa = tracks[RIVAL]
    along, off = cl.project(xa)
    k = int(np.argmax((ta > onset + 30) & (off > 4.0) & (along > 0.9 * cl.length))) - 1
    s_div, t_div_a = float(along[k]), float(ta[k])
    n = S[(S.driver_id == CAR) & S.t_s.between(onset + 20, t1) & (S.lap == 14)]
    t_div_n = float(np.interp(s_div, n.s_m.to_numpy(), n.t_s.to_numpy()))
    t_commit_n = float(np.interp(commit, n.s_m.to_numpy(), n.t_s.to_numpy()))
    laps = pd.read_parquet(SILVER_DIR / "laps.parquet", columns=["year", "round", "session_id", "driver_id",
                                                                 "lap_number", "pit_out_session_s"])
    a_out = float(laps[(laps.year == YEAR) & (laps["round"] == RND) & (laps.session_id == "R")
                       & (laps.driver_id == RIVAL) & (laps.lap_number == 15)].pit_out_session_s.iloc[0])
    m = (ta >= t_div_a - 0.5) & (ta <= a_out + 3)
    pit_path = xa[m]

    p = pd.DataFrame(inst["rows"])[["t_s", "p_flag"]]
    return dict(inst=inst, best=best, onset=onset, call=call, vsc=vsc, t0=t0, t1=t1, cl=cl, commit=commit,
                tracks=tracks, s_div=s_div, t_div_a=t_div_a, t_div_n=t_div_n, t_commit_n=t_commit_n,
                pit_path=pit_path, p=p, a_out=a_out)


def at(track, t):
    tt, xy = track
    return np.array([np.interp(t, tt, xy[:, 0]), np.interp(t, tt, xy[:, 1])])


def nor_left(D, t):
    """Norris in the PACE world: his own line until the pit entry, then Antonelli's pit-lane run."""
    if t < D["t_div_n"]:
        return at(D["tracks"][CAR], t)
    return at(D["tracks"][RIVAL], D["t_div_a"] + (t - D["t_div_n"]))


def clip_times(D):
    """Real seconds shown in each frame: fast while nothing is decided, slower around the call."""
    o = D["onset"]
    segs = [(D["t0"], o + 26, 4.0), (o + 26, o + 47, 2.0), (o + 47, D["t1"], 4.0)]
    out = []
    for a, b, speed in segs:
        out += list(np.arange(a, b, speed / FPS))
    return np.array(out + [D["t1"]]), segs


# ---------------------------------------------------------------- drawing
def build(D):
    fig = plt.figure(figsize=(12, 6.75), dpi=100)
    cl = D["cl"]
    ring = rot(np.vstack([cl.xy, cl.xy[:1]]))
    pit = rot(D["pit_path"])
    commit_xy = rot(cl.xy[np.searchsorted(cl.s, D["commit"])])
    entry_xy = rot(cl.xy[min(np.searchsorted(cl.s, D["s_div"]), len(cl.s) - 1)])

    # camera: the whole circuit, then the last corners and the pit straight
    full_lo, full_hi = ring.min(0) - 60, ring.max(0) + 60
    stro = rot(at(D["tracks"][CULPRIT], D["onset"] + 10))[None]
    tight = np.vstack([rot(cl.xy[(cl.s > D["commit"] - 260) | (cl.s < 60)]), stro])
    wide = np.vstack([rot(cl.xy[(cl.s > D["commit"] - 330)]), pit, stro])
    zoom = [(tight.min(0) - 75, tight.max(0) + 75), (wide.min(0) - 45, wide.max(0) + 45)]

    panels = {}
    for side, x0 in (("pace", 0.015), ("real", 0.508)):
        ax = fig.add_axes([x0, 0.2, 0.477, 0.63])
        ax.set_facecolor(PANEL)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks([]), ax.set_yticks([])
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, transform=ax.transAxes, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc=PANEL, ec="none", zorder=0))
        ax.patch.set_alpha(0)
        glow, = ax.plot(*ring.T, color=FLAG, lw=11, alpha=0.0, solid_capstyle="round", zorder=1)
        ax.plot(*pit.T, color="#7A8594", lw=2.2, ls=(0, (3, 2)), zorder=1.5)
        ax.plot(*ring.T, color=TRACK, lw=7, solid_capstyle="round", zorder=2)
        # finish line, pit entry and the last place a box call still makes the entry
        ax.plot(*commit_xy, marker="o", ms=6, mfc=BG, mec=INK, mew=1.5, zorder=3)
        lc = ax.annotate("last chance\nto box", commit_xy, xytext=(10, 0), textcoords="offset points", fontsize=8,
                         color=MUTED, va="center", ha="left", zorder=3, alpha=0)
        others = ax.scatter([], [], s=34, color=CAR_DOT, linewidths=0, zorder=4)
        rival = ax.scatter([], [], s=46, color="#C9CED6", linewidths=0, zorder=5)
        rival_t = ax.annotate(RIVAL, (0, 0), xytext=(0, -13), textcoords="offset points", fontsize=8.5, color=MUTED,
                              ha="center", va="top", fontfamily=NUM, zorder=5)
        haz = ax.scatter([], [], s=150, marker="^", color=HAZARD, edgecolors=BG, linewidths=1, zorder=6)
        haz_ring = ax.scatter([], [], s=0, facecolors="none", edgecolors=HAZARD, linewidths=2, zorder=5.5)
        haz_t = ax.annotate("STROLL\nSTOPS", (0, 0), xytext=(-12, 0), textcoords="offset points", fontsize=8,
                            color=HAZARD, ha="right", va="center", fontfamily=NUM, zorder=6, alpha=0)
        col = PACE if side == "pace" else INK
        trail, = ax.plot([], [], color=col, lw=3, alpha=0.45, solid_capstyle="round", zorder=6)
        car_ring = ax.scatter([], [], s=230, facecolors="none", edgecolors=col, linewidths=2.2, zorder=7)
        car = ax.scatter([], [], s=90, color=INK, edgecolors=BG, linewidths=1.2, zorder=8)
        car_t = ax.annotate(CAR, (0, 0), xytext=(13, 0), textcoords="offset points", fontsize=12, color=col,
                            ha="left", va="center", fontfamily=NUM, fontweight="bold", zorder=8)
        tyre_t = ax.annotate("M", (0, 0), xytext=(48, 0), textcoords="offset points", fontsize=8, color=TYRE["MEDIUM"],
                             ha="center", va="center", fontfamily=NUM, fontweight="bold", zorder=8,
                             bbox=dict(boxstyle="circle,pad=0.3", fc="#20242B", ec=TYRE["MEDIUM"], lw=2.2))
        tyre = ax.scatter([], [], s=60, color=TYRE["MEDIUM"], edgecolors="#20242B", linewidths=2.5, zorder=8)
        vsc = ax.text(0.5, 0.95, "VIRTUAL SAFETY CAR", transform=ax.transAxes, ha="center", va="top", fontsize=12,
                      fontfamily=NUM, fontweight="bold", color=FLAG_INK, alpha=0, zorder=9,
                      bbox=dict(boxstyle="round,pad=0.4,rounding_size=0.5", fc=FLAG, ec="none", alpha=0))
        card = FancyBboxPatch((0.035, 0.04), 0.93, 0.27, transform=ax.transAxes, boxstyle="round,pad=0,rounding_size=0.03",
                              fc=BG, ec="#2B313A", lw=1.2, alpha=0, zorder=8.5)
        ax.add_patch(card)
        end_big = ax.text(0.5, 0.2, "", transform=ax.transAxes, ha="center", va="center", fontsize=30,
                          fontfamily=NUM, fontweight="bold", color=col, alpha=0, zorder=9)
        end_small = ax.text(0.5, 0.09, "", transform=ax.transAxes, ha="center", va="center", fontsize=11,
                            color=MUTED, alpha=0, zorder=9)
        panels[side] = dict(ax=ax, glow=glow, others=others, rival=rival, rival_t=rival_t, haz=haz, haz_ring=haz_ring,
                            haz_t=haz_t, trail=trail, car_ring=car_ring, car=car, car_t=car_t, tyre=tyre, tyre_t=tyre_t, vsc=vsc,
                            lc=lc, card=card, end_big=end_big, end_small=end_small)

    # headers
    def header(x, name, fc, tc):
        fig.text(x, 0.905, name, fontsize=17, fontfamily=NUM, fontweight="bold", color=tc, va="center",
                 bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.5", fc=fc, ec="none"))
    header(0.022, "PACE", PACE, BG)
    header(0.515, "REALITY", "#2B313A", INK)
    badges = {
        "pace": fig.text(0.115, 0.905, "", fontsize=15, fontfamily=NUM, fontweight="bold", va="center"),
        "real": fig.text(0.637, 0.905, "", fontsize=15, fontfamily=NUM, fontweight="bold", va="center"),
    }
    # flag-risk meter (PACE only): the model's chance that a flag comes in the next minutes
    fig.text(0.215, 0.905, "FLAG RISK", fontsize=8.5, color=MUTED, va="center", fontfamily=NUM)
    mx, mw = 0.27, 0.13
    fig.patches.append(FancyBboxPatch((mx, 0.895), mw, 0.02, boxstyle="round,pad=0,rounding_size=0.008",
                                      transform=fig.transFigure, fc="#262C35", ec="none"))
    meter = FancyBboxPatch((mx, 0.895), 0.0, 0.02, boxstyle="round,pad=0,rounding_size=0.008",
                           transform=fig.transFigure, fc=PACE, ec="none")
    fig.patches.append(meter)
    meter_t = fig.text(mx + mw + 0.008, 0.905, "", fontsize=13, fontfamily=NUM, color=INK, va="center")

    clock = fig.text(0.985, 0.915, "", fontsize=24, fontfamily=NUM, fontweight="bold", ha="right", va="center")
    clock_s = fig.text(0.985, 0.865, "", fontsize=8.5, color=MUTED, ha="right", va="center")
    fig.text(0.015, 0.975, "MADRID 2026 · LAP 14 · NORRIS LEADS", fontsize=10, fontfamily=NUM, color=MUTED,
             va="center")

    # timeline, in seconds from Stroll slowing
    tl = fig.add_axes([0.04, 0.06, 0.92, 0.08])
    tl.set_facecolor(BG)
    for sp in tl.spines.values():
        sp.set_visible(False)
    tl.set_yticks([])
    o = D["onset"]
    lo, hi = D["t0"] - o, D["t1"] - o
    tl.set_xlim(lo, hi), tl.set_ylim(0, 1)
    tl.set_xticks(range(0, int(hi) + 1, 10))
    tl.set_xticklabels([f"+{v} s" if v else "0" for v in range(0, int(hi) + 1, 10)], fontsize=8, color=FAINT,
                       fontfamily=NUM)
    tl.tick_params(length=0, pad=2)
    tl.add_patch(FancyBboxPatch((lo, 0.3), hi - lo, 0.14, boxstyle="round,pad=0,rounding_size=0.07",
                                fc="#262C35", ec="none", mutation_aspect=0.15))
    tl.add_patch(FancyBboxPatch((D["vsc"] - o, 0.3), hi - (D["vsc"] - o), 0.14, boxstyle="round,pad=0,rounding_size=0.07",
                                fc=FLAG, ec="none", mutation_aspect=0.15, alpha=0.85))
    events = [(0, HAZARD, "^", "Stroll slows"), (D["call"] - o, PACE, "D", "PACE: BOX"),
              (D["t_commit_n"] - o, INK, "o", "last chance"), (D["vsc"] - o, FLAG, "s", "VSC")]
    for i, (x, c, mk, lab) in enumerate(events):
        tl.plot(x, 0.37, marker=mk, ms=9 if mk != "o" else 7, color=c, mec=BG, mew=1, zorder=4)
        tl.text(x, 0.78 if i % 2 == 0 else 0.78, lab, ha="center", va="center", fontsize=8.5, color=c,
                fontfamily=NUM, zorder=4)
    head, = tl.plot([lo, lo], [0.18, 0.56], color=INK, lw=2, zorder=5)
    done = tl.add_patch(FancyBboxPatch((lo, 0.3), 0.0, 0.14, boxstyle="round,pad=0,rounding_size=0.07",
                                       fc="#FFFFFF", ec="none", alpha=0.18, mutation_aspect=0.15, zorder=3))
    speed = tl.text(hi, -0.35, "", ha="right", va="center", fontsize=8, color=FAINT, fontfamily=NUM)

    return dict(fig=fig, panels=panels, badges=badges, meter=meter, meter_t=meter_t, mw=mw, clock=clock,
                clock_s=clock_s, head=head, done=done, speed=speed, full=(full_lo, full_hi), zoom=zoom,
                lo=lo)


def camera(F, ax, t, D):
    o = D["onset"]
    u = ease((t - (o + 22)) / 8.0)
    w = ease((t - (o + 49)) / 5.0)
    (tl, th), (wl, wh) = F["zoom"]
    zl, zh = (1 - w) * tl + w * wl, (1 - w) * th + w * wh
    lo = (1 - u) * F["full"][0] + u * zl
    hi = (1 - u) * F["full"][1] + u * zh
    c, span = (lo + hi) / 2, hi - lo
    bb = ax.get_window_extent()
    aspect = bb.width / bb.height
    if span[0] / span[1] < aspect:
        span[0] = span[1] * aspect
    else:
        span[1] = span[0] / aspect
    ax.set_xlim(c[0] - span[0] / 2, c[0] + span[0] / 2)
    ax.set_ylim(c[1] - span[1] / 2, c[1] + span[1] / 2)
    return u


def draw(F, D, t, end: float = 0.0, speed_x: float = 4.0):
    o = D["onset"]
    for side, P in F["panels"].items():
        ax = P["ax"]
        u = camera(F, ax, t, D)
        xy = {d: rot(at(tr, t)) for d, tr in D["tracks"].items()}
        me = rot(nor_left(D, t)) if side == "pace" else xy[CAR]
        rest = [v for d, v in xy.items() if d not in (CAR, RIVAL, CULPRIT)]
        P["others"].set_offsets(np.array(rest))
        P["rival"].set_offsets([xy[RIVAL]])
        P["rival_t"].xy = tuple(xy[RIVAL])
        P["rival_t"].set_alpha(u)
        # Stroll: a plain dot until he slows, then the hazard and a ring that pulses outwards
        s = xy[CULPRIT]
        if t < o:
            P["others"].set_offsets(np.array(rest + [s]))
            P["haz"].set_offsets(np.empty((0, 2)))
            P["haz_ring"].set_offsets(np.empty((0, 2)))
        else:
            P["haz"].set_offsets([s])
            ph = ((t - o) % 2.0) / 2.0
            P["haz_ring"].set_offsets([s])
            P["haz_ring"].set_sizes([150 + 1400 * ph])
            P["haz_ring"].set_alpha(0.8 * (1 - ph))
        P["haz_t"].xy = tuple(s)
        P["haz_t"].set_alpha(min(1.0, max(0.0, (t - o) / 1.5)) * (1 - 0.6 * u) if t >= o else 0)
        P["lc"].set_alpha(u)
        # the car
        past = np.arange(max(D["t0"], t - 2.5), t, 0.1)
        tr = np.array([rot(nor_left(D, q)) if side == "pace" else rot(at(D["tracks"][CAR], q)) for q in past]) \
            if len(past) > 1 else np.empty((0, 2))
        P["trail"].set_data(*(tr.T if len(tr) else ([], [])))
        P["car"].set_offsets([me])
        P["car_ring"].set_offsets([me])
        P["car_t"].xy = tuple(me)
        boxed = side == "pace" and t >= D["t_div_n"] + 11.0       # new tyres on, in the box
        P["tyre"].set_offsets([me])
        P["tyre"].set_color(TYRE["HARD"] if boxed else TYRE["MEDIUM"])
        P["tyre"].set_edgecolor("#20242B")
        P["tyre"].set_sizes([0])
        P["tyre_t"].xy = tuple(me)
        in_pit = side == "pace" and D["t_div_n"] <= t <= D["t_div_n"] + (D["a_out"] - D["t_div_a"])
        P["car_t"].set_text(f"{CAR} · PIT" if in_pit else CAR)
        P["tyre_t"].set_position((80 if in_pit else 48, 0))
        c = TYRE["HARD"] if boxed else TYRE["MEDIUM"]
        P["tyre_t"].set_text("H" if boxed else "M"), P["tyre_t"].set_color(c)
        P["tyre_t"].get_bbox_patch().set_edgecolor(c)
        # VSC
        v = min(1.0, max(0.0, (t - D["vsc"]) / 0.8))
        P["glow"].set_alpha(0.35 * v)
        P["vsc"].set_alpha(v)
        P["vsc"].get_bbox_patch().set_alpha(v)
        P["end_big"].set_alpha(end), P["end_small"].set_alpha(end), P["card"].set_alpha(0.94 * end)

    # badges
    bp = F["badges"]["pace"]
    if t < D["call"]:
        bp.set_text("WAIT"), bp.set_color(FAINT), bp.set_bbox(dict(boxstyle="round,pad=0.35,rounding_size=0.5",
                                                                    fc="none", ec=FAINT, lw=1.5))
    else:
        pulse = 0.55 + 0.45 * abs(np.cos((t - D["call"]) * np.pi)) if t - D["call"] < 4 else 1.0
        bp.set_text("BOX"), bp.set_color(BG)
        bp.set_bbox(dict(boxstyle="round,pad=0.35,rounding_size=0.5", fc=PACE, ec="none", alpha=pulse))
    br = F["badges"]["real"]
    if t < D["t_commit_n"]:
        br.set_text("NO CALL"), br.set_color(FAINT)
        br.set_bbox(dict(boxstyle="round,pad=0.35,rounding_size=0.5", fc="none", ec=FAINT, lw=1.5))
    else:
        br.set_text("STAYS OUT"), br.set_color(INK)
        br.set_bbox(dict(boxstyle="round,pad=0.35,rounding_size=0.5", fc="#4A515C", ec="none"))
    # flag risk
    p = D["p"]
    pv = float(np.interp(t, p.t_s, p.p_flag, left=0.0, right=float(p.p_flag.iloc[-1]))) if t >= p.t_s.iloc[0] else 0.0
    if t >= D["vsc"]:
        pv = 1.0
    F["meter"].set_width(F["mw"] * pv)
    F["meter"].set_visible(pv > 0.03)
    F["meter"].set_facecolor(FLAG if t >= D["vsc"] else PACE)
    F["meter_t"].set_text("VSC" if t >= D["vsc"] else f"{pv * 100:.0f}%")
    # clock and timeline
    dt = t - o
    F["clock"].set_text(f"{'+' if dt >= 0 else '-'}{abs(dt):.1f} s")
    F["clock_s"].set_text("since Stroll slows" if dt >= 0 else "until Stroll slows")
    F["head"].set_xdata([dt, dt])
    F["done"].set_width(max(0.0, dt - F["lo"]))
    F["speed"].set_text("" if end else f"PLAYING {speed_x:.0f}x")


def main() -> None:
    D = load()
    print(f"onset {D['onset']}, call {D['call']}, commit {D['t_commit_n']:.1f}, VSC {D['vsc']}, "
          f"NOR at pit entry {D['t_div_n']:.1f}, ANT {D['t_div_a']:.1f}, cars {len(D['tracks'])}")
    F = build(D)
    fig = F["fig"]
    pl, pr = F["panels"]["pace"], F["panels"]["real"]
    gain = D["best"]["gain"]
    pl["end_big"].set_text(f"+{gain:.1f} pts")
    pl["end_small"].set_text("Stroll stopped, VSC likely · a stop under it costs less")
    pr["end_big"].set_text("1 lap late")
    pr["end_big"].set_color(INK)
    pr["end_small"].set_text(f"passes the pit {D['vsc'] - D['t_commit_n']:.1f} s before the VSC · "
                             f"Antonelli takes the cheap stop")

    times, segs = clip_times(D)
    frames, durs = [], []

    def grab():
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    for i, t in enumerate(times):
        sp = next(s for a, b, s in segs if a <= t <= b + 1e-9)
        draw(F, D, float(t), speed_x=sp)
        frames.append(grab())
        durs.append(900 if i == 0 else round(1000 / FPS))
    for k in range(1, 9):                                  # outcome cards fade in, then hold
        draw(F, D, D["t1"], end=k / 8)
        frames.append(grab())
        durs.append(round(1000 / FPS))
    durs[-1] = 3500

    OUT.mkdir(parents=True, exist_ok=True)
    still_t = D["call"] + 1.0
    draw(F, D, still_t, speed_x=2)
    fig.savefig(OUT / "madrid_call_still.png", dpi=100, facecolor=BG)

    # one palette for every frame, so colours do not flicker
    sample = Image.new("RGB", (frames[0].width, frames[0].height * 4))
    for j, idx in enumerate(np.linspace(0, len(frames) - 1, 4).astype(int)):
        sample.paste(frames[idx], (0, frames[0].height * j))
    pal = sample.quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    path = OUT / "madrid_call.gif"
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True, disposal=1)
    print(f"{path}: {len(q)} frames, {sum(durs) / 1000:.1f} s, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

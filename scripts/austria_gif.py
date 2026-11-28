"""Austria 2026, lap 12: PACE keeps Hamilton out; Ferrari boxed him from P2 (animated GIF).

    python scripts/austria_gif.py           # -> paper/figures/austria_call.gif (+ austria_call_still.png)

Left, PACE: live mode on lap 12 says stay out (main call: stop on lap 15, then 43; artifacts/review/
2026_ferrari_scan/live_8.json). With hindsight the best was lap 18 then 44, +6.2 points over Ferrari's plan
(+4.3 to +6.9 over the 11 model versions; scan.jsonl, robust_8_HAM_L18.json).
Right, reality: Hamilton boxes from P2 on lap 12 and rejoins P11, behind the cars that had not stopped.

Every car is drawn where the position feed puts it. The one thing that did not happen is Hamilton staying
out on the left: from the pit entry on, he follows his own lap-11 line and speed (medium tyres, green flag)
one lap later. Positions are counted from distance run. Same style as madrid_gif.py; no logos, no team colours.
"""

from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from PIL import Image

from pace_f1.analysis.incidents import TEL, race_samples
from pace_f1.data.geometry import XY_SCALE
from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT, SILVER_DIR

YEAR, RND, CAR, LAP = 2026, 8, "HAM", 12
OUT = PROJECT_ROOT / "paper" / "figures"
SCAN = ARTIFACT_DIR / "review" / "2026_ferrari_scan"

BG, PANEL, TRACK = "#0E1116", "#151A21", "#3A424E"
INK, MUTED, FAINT = "#F2F4F7", "#9AA3AF", "#5C6573"
PACE, TEAM = "#22C1AC", "#8A8F98"
WARN = "#FF7A45"
TYRE = {"MEDIUM": "#F2C200", "HARD": "#F4F4F4"}
CAR_DOT = "#6E7785"
FPS = 15

try:
    font_manager.fontManager.addfont("C:/Windows/Fonts/bahnschrift.ttf")
    NUM = "Bahnschrift"
except Exception:
    NUM = "DejaVu Sans"
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # Bahnschrift ships one weight
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "figure.facecolor": BG})


def ease(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


# ---------------------------------------------------------------- data
def load():
    S, cl = race_samples(YEAR, RND)
    L = cl.length
    laps = pd.read_parquet(SILVER_DIR / "laps.parquet")
    laps = laps[(laps.year == YEAR) & (laps["round"] == RND) & (laps.session_id == "R")]
    me = laps[laps.driver_id == CAR].set_index("lap_number")
    pit_in = float(me.at[LAP, "pit_in_session_s"])
    pit_out = float(me.at[LAP + 1, "pit_out_session_s"])
    finish = int(laps[laps.lap_number == laps.lap_number.max()].set_index("driver_id").position.get(CAR, 5))

    pos = pd.read_parquet(TEL / f"pos_{YEAR}_{RND:02d}.parquet")
    pos = pos[pos.t_s.between(pit_in - 160, pit_in + 120)].sort_values("t_s")
    tracks = {d: (p.t_s.to_numpy(), p[["x", "y"]].to_numpy(float) * XY_SCALE) for d, p in pos.groupby("driver_id")}

    # where Hamilton left the racing line on lap 12, and when he passed the same place on lap 11
    tt, xy = tracks[CAR]
    along, off = cl.project(xy)
    k = int(np.argmax((tt > pit_in - 20) & (off > 4.0))) - 1
    s_div, t_div = float(along[k]), float(tt[k])
    # switch worlds before he brakes for the pit lane, at full racing speed
    t_sw = t_div - 4.0
    s_sw = float(np.interp(t_sw, tt, along))
    w = (tt > t_sw - 85) & (tt < t_sw - 60)               # the same place one lap earlier
    a11 = along[w]
    j = int(np.argmin(np.abs(a11 - s_sw)))
    t_sw11 = float(tt[w][j] + (s_sw - a11[j]) / max(1.0, np.median(np.diff(a11) / np.diff(tt[w]))))
    shift = t_sw - t_sw11                        # one lap of his own green running
    pit_path = xy[(tt >= t_div - 0.5) & (tt <= pit_out + 6)]

    # distance run, for the running order: the lap from the timing, the place on it from the position feed
    prog = {}
    for d, (td, xyd) in tracks.items():
        g = S[(S.driver_id == d) & S.t_s.between(td[0], td[0] + 5)]
        if g.empty:
            continue
        s, _ = cl.project(xyd)
        step = np.diff(s)
        step = np.where(step < -L / 2, step + L, np.where(step > L / 2, step - L, step))
        lap0 = int(g.lap.iloc[0]) - (1 if (g.s_m.iloc[0] > L / 2 and s[0] < L / 2) else 0)
        prog[d] = (td, (lap0 - 1) * L + s[0] + np.r_[0.0, np.cumsum(step)])
    live = json.loads((SCAN / "live_8.json").read_text(encoding="utf-8"))
    scan = [json.loads(x) for x in (SCAN / "scan.jsonl").read_text(encoding="utf-8").splitlines()]
    row = next(r for r in scan if r["round"] == RND and r["driver"] == CAR and r["stop"] == LAP)
    alt = next(x for x in row["by_lap"] if x["first_stop"] == 18)
    rob = json.loads((SCAN / "robust_8_HAM_L18.json").read_text(encoding="utf-8"))
    return dict(cl=cl, tracks=tracks, prog=prog, pit_in=pit_in, pit_out=pit_out, t_div=t_div, s_div=s_div,
                shift=shift, pit_path=pit_path, t_sw=t_sw, t0=t_div - 15.0, t1=pit_out + 22.0, finish=finish,
                limit=live["limit"]["MEDIUM"], age=int(me.at[LAP, "tyre_life"]), alt=alt,
                rob=(min(v["gain"] for v in rob), max(v["gain"] for v in rob)))


def at(track, t):
    tt, xy = track
    return np.array([np.interp(t, tt, xy[:, 0]), np.interp(t, tt, xy[:, 1])])


def me_left(D, t):
    """Hamilton in the PACE world: his own lap-12 line to the pit entry, then his lap-11 line, one lap on."""
    tr = D["tracks"][CAR]
    return at(tr, t) if t < D["t_sw"] else at(tr, t - D["shift"])


def place(D, t, side):
    """Running position from distance run (left: Hamilton one lap on along his lap-11 run)."""
    run = {d: float(np.interp(t, *p)) for d, p in D["prog"].items() if p[0][0] <= t <= p[0][-1]}
    if side == "pace" and t >= D["t_sw"]:
        run[CAR] = float(np.interp(t - D["shift"], *D["prog"][CAR])) + D["cl"].length
    return 1 + sum(v > run[CAR] + 3.0 for d, v in run.items() if d != CAR)


def clip_times(D):
    a = D["t_div"]
    segs = [(D["t0"], a - 4, 3.0), (a - 4, a + 8, 2.0), (a + 8, D["t1"], 3.0)]
    out = []
    for lo, hi, sp in segs:
        out += list(np.arange(lo, hi, sp / FPS))
    return np.array(out + [D["t1"]]), segs


# ---------------------------------------------------------------- drawing
def chip(fig_or_ax, x, y, s, fc, tc, size=11, transform=None, ec="none"):
    kw = {"transform": transform} if transform is not None else {}
    return fig_or_ax.text(x, y, s, fontsize=size, fontfamily=NUM, fontweight="bold", color=tc, va="center", **kw,
                          bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.5", fc=fc, ec=ec))


def build(D):
    fig = plt.figure(figsize=(12, 6.75), dpi=100)
    cl = D["cl"]
    ring = np.vstack([cl.xy, cl.xy[:1]])
    pit = D["pit_path"]
    full = (ring.min(0) - 50, ring.max(0) + 50)
    zoom = (pit.min(0) - 70, pit.max(0) + 70)

    panels = {}
    for side, x0 in (("pace", 0.015), ("real", 0.508)):
        ax = fig.add_axes([x0, 0.2, 0.477, 0.6])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks([]), ax.set_yticks([])
        ax.patch.set_alpha(0)
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, transform=ax.transAxes, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc=PANEL, ec="none", zorder=0))
        ax.plot(*pit.T, color="#7A8594", lw=2.0, ls=(0, (3, 2)), zorder=1.5)
        ax.plot(*ring.T, color=TRACK, lw=5.5, solid_capstyle="round", zorder=2)
        others = ax.scatter([], [], s=34, color=CAR_DOT, linewidths=0, zorder=4)
        col = PACE if side == "pace" else INK
        trail, = ax.plot([], [], color=col, lw=3, alpha=0.45, solid_capstyle="round", zorder=6)
        ring_m = ax.scatter([], [], s=230, facecolors="none", edgecolors=col, linewidths=2.2, zorder=7)
        car = ax.scatter([], [], s=90, color=INK, edgecolors=BG, linewidths=1.2, zorder=8)
        lab = ax.annotate(CAR, (0, 0), xytext=(13, 0), textcoords="offset points", fontsize=12, color=col,
                          ha="left", va="center", fontfamily=NUM, fontweight="bold", zorder=8)
        tyre = ax.annotate("M", (0, 0), xytext=(48, 0), textcoords="offset points", fontsize=8,
                           color=TYRE["MEDIUM"], ha="center", va="center", fontfamily=NUM, fontweight="bold", zorder=8,
                           bbox=dict(boxstyle="circle,pad=0.3", fc="#20242B", ec=TYRE["MEDIUM"], lw=2.2))
        # running position, big, top right of the map
        pos_t = ax.text(0.965, 0.93, "", transform=ax.transAxes, ha="right", va="top", fontsize=40,
                        fontfamily=NUM, fontweight="bold", color=col, zorder=9)
        ax.text(0.965, 0.75, "RUNNING", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED,
                zorder=9)
        card = FancyBboxPatch((0.035, 0.04), 0.93, 0.27, transform=ax.transAxes, boxstyle="round,pad=0,rounding_size=0.03",
                              fc=BG, ec="#2B313A", lw=1.2, alpha=0, zorder=8.5)
        ax.add_patch(card)
        end_big = ax.text(0.5, 0.2, "", transform=ax.transAxes, ha="center", va="center", fontsize=30,
                          fontfamily=NUM, fontweight="bold", color=col, alpha=0, zorder=9)
        end_small = ax.text(0.5, 0.09, "", transform=ax.transAxes, ha="center", va="center", fontsize=11,
                            color=MUTED, alpha=0, zorder=9)
        panels[side] = dict(ax=ax, others=others, trail=trail, ring=ring_m, car=car, lab=lab, tyre=tyre, pos=pos_t,
                            card=card, end_big=end_big, end_small=end_small)

    # headers: the call on each side
    chip(fig, 0.022, 0.905, "PACE", PACE, BG, size=17)
    chip(fig, 0.115, 0.905, "STAY OUT", PACE, BG, size=15)
    chip(fig, 0.515, 0.905, "REALITY", "#2B313A", INK, size=17)
    chip(fig, 0.637, 0.905, "BOX", "#4A515C", INK, size=15)
    # why: the tyre still has life, and a stop now puts him out in traffic
    # why, on one line above the PACE map: the tyre still has life; a stop now puts him out in traffic
    y = 0.835
    why = [fig.text(0.03, y, "M", fontsize=8, fontfamily=NUM, fontweight="bold", color=TYRE["MEDIUM"], va="center",
                    ha="center", bbox=dict(boxstyle="circle,pad=0.3", fc="#20242B", ec=TYRE["MEDIUM"], lw=2.2))]
    bx, bw = 0.045, 0.08
    for w_, fc in ((bw, "#262C35"), (bw * D["age"] / D["limit"], TYRE["MEDIUM"])):
        pt = FancyBboxPatch((bx, y - 0.009), w_, 0.018, transform=fig.transFigure,
                            boxstyle="round,pad=0,rounding_size=0.006", fc=fc, ec="none")
        fig.patches.append(pt)
        why.append(pt)
    why.append(fig.text(bx + bw + 0.008, y, f"{D['age']} / {D['limit']} LAPS · STILL FAST", fontsize=10,
                        fontfamily=NUM, color=INK, va="center"))
    why.append(fig.text(0.3, y, "BOX NOW  →  OUT IN TRAFFIC", fontsize=10, fontweight="bold", color=WARN,
                        va="center"))
    for w in why:
        w.set_alpha(0)

    clock = fig.text(0.985, 0.915, "", fontsize=24, fontfamily=NUM, fontweight="bold", ha="right", va="center")
    clock_s = fig.text(0.985, 0.865, "", fontsize=8.5, color=MUTED, ha="right", va="center")
    fig.text(0.015, 0.975, "AUSTRIA 2026 · LAP 12 · HAMILTON P2 ON 12-LAP MEDIUMS", fontsize=10, fontfamily=NUM,
             color=MUTED, va="center")

    # timeline, seconds from the pit entry
    tl = fig.add_axes([0.04, 0.06, 0.92, 0.08])
    tl.set_facecolor(BG)
    for sp in tl.spines.values():
        sp.set_visible(False)
    tl.set_yticks([])
    o = D["t_div"]
    lo, hi = D["t0"] - o, D["t1"] - o
    tl.set_xlim(lo, hi), tl.set_ylim(0, 1)
    ticks = list(range(-10, int(hi) + 1, 10))
    tl.set_xticks(ticks)
    tl.set_xticklabels([f"{v:+d} s" if v else "0" for v in ticks], fontsize=8, color=FAINT, fontfamily=NUM)
    tl.tick_params(length=0, pad=2)
    tl.add_patch(FancyBboxPatch((lo, 0.3), hi - lo, 0.14, boxstyle="round,pad=0,rounding_size=0.07",
                                fc="#262C35", ec="none", mutation_aspect=0.15))
    tl.add_patch(FancyBboxPatch((0, 0.3), D["pit_out"] - o, 0.14, boxstyle="round,pad=0,rounding_size=0.07",
                                fc="#4A515C", ec="none", mutation_aspect=0.15))
    for x, c, mk, txt in [(lo + 1.2, PACE, "D", "PACE: STAY OUT"), (0, INK, "o", "Ferrari boxes"),
                          (D["pit_out"] - o, WARN, "^", "rejoins in traffic")]:
        tl.plot(x, 0.37, marker=mk, ms=9 if mk != "o" else 7, color=c, mec=BG, mew=1, zorder=4)
        tl.text(x, 0.78, txt, ha="left" if x == lo + 1.2 else "center", va="center", fontsize=8.5, color=c,
                fontfamily=NUM, zorder=4)
    head, = tl.plot([lo, lo], [0.18, 0.56], color=INK, lw=2, zorder=5)
    done = tl.add_patch(FancyBboxPatch((lo, 0.3), 0.0, 0.14, boxstyle="round,pad=0,rounding_size=0.07",
                                       fc="#FFFFFF", ec="none", alpha=0.18, mutation_aspect=0.15, zorder=3))
    speed = tl.text(hi, -0.35, "", ha="right", va="center", fontsize=8, color=FAINT, fontfamily=NUM)
    return dict(fig=fig, panels=panels, why=why, clock=clock, clock_s=clock_s, head=head, done=done, speed=speed,
                full=full, zoom=zoom, lo=lo)


def camera(F, ax, t, D, side):
    a = D["t_div"]
    u = 0.0 if side == "pace" else ease((t - (a - 9)) / 6.0) * (1 - ease((t - (D["pit_out"] + 9)) / 6.0))
    lo = (1 - u) * F["full"][0] + u * F["zoom"][0]
    hi = (1 - u) * F["full"][1] + u * F["zoom"][1]
    c, span = (lo + hi) / 2, hi - lo
    bb = ax.get_window_extent()
    asp = bb.width / bb.height
    if span[0] / span[1] < asp:
        span[0] = span[1] * asp
    else:
        span[1] = span[0] / asp
    ax.set_xlim(c[0] - span[0] / 2, c[0] + span[0] / 2)
    ax.set_ylim(c[1] - span[1] / 2, c[1] + span[1] / 2)


def draw(F, D, t, end: float = 0.0, speed_x: float = 3.0):
    for side, P in F["panels"].items():
        camera(F, P["ax"], t, D, side)
        xy = {d: at(tr, t) for d, tr in D["tracks"].items() if tr[0][0] <= t <= tr[0][-1]}
        me = me_left(D, t) if side == "pace" else xy[CAR]
        P["others"].set_offsets(np.array([v for d, v in xy.items() if d != CAR]))
        past = np.arange(max(D["t0"], t - 2.5), t, 0.1)
        tr = np.array([me_left(D, q) if side == "pace" else at(D["tracks"][CAR], q) for q in past]) \
            if len(past) > 1 else np.empty((0, 2))
        P["trail"].set_data(*(tr.T if len(tr) else ([], [])))
        for k in ("car", "ring"):
            P[k].set_offsets([me])
        P["lab"].xy = P["tyre"].xy = tuple(me)
        in_pit = side == "real" and D["t_div"] <= t <= D["pit_out"]
        P["lab"].set_text(f"{CAR} · PIT" if in_pit else CAR)
        P["tyre"].set_position((80 if in_pit else 48, 0))
        new = side == "real" and t >= D["pit_in"] + 6.0
        c = TYRE["HARD"] if new else TYRE["MEDIUM"]
        P["tyre"].set_text("H" if new else "M"), P["tyre"].set_color(c)
        P["tyre"].get_bbox_patch().set_edgecolor(c)
        p = place(D, t, side)
        P["pos"].set_text(f"P{p}")
        P["pos"].set_color(WARN if (side == "real" and p > 4) else (PACE if side == "pace" else INK))
        P["end_big"].set_alpha(end), P["end_small"].set_alpha(end), P["card"].set_alpha(0.94 * end)
    for i, w in enumerate(F["why"]):
        w.set_alpha(min(1.0, max(0.0, (t - D["t0"] - (0.6 if i < 4 else 2.4)) / 1.0)))
    dt = t - D["t_div"]
    F["clock"].set_text(f"{'+' if dt >= 0 else '-'}{abs(dt):.1f} s")
    F["clock_s"].set_text("since the pit entry" if dt >= 0 else "to the pit entry")
    F["head"].set_xdata([dt, dt])
    F["done"].set_width(max(0.0, dt - F["lo"]))
    F["done"].set_visible(dt - F["lo"] > 0.5)
    F["speed"].set_text("" if end else f"PLAYING {speed_x:.0f}x")


def main() -> None:
    D = load()
    print(f"pit entry {D['t_div']:.1f} (s {D['s_div']:.0f} m), pit in {D['pit_in']}, out {D['pit_out']}, "
          f"lap shift {D['shift']:.1f} s, medium {D['age']}/{D['limit']}, finish P{D['finish']}, "
          f"alt {D['alt']['plan']} {D['alt']['gain']:+.2f}, versions {D['rob'][0]:+.1f} to {D['rob'][1]:+.1f}")
    F = build(D)
    fig = F["fig"]
    pl, pr = F["panels"]["pace"], F["panels"]["real"]
    pl["end_big"].set_text(f"+{D['alt']['gain']:.1f} pts")
    pl["end_small"].set_text(f"medium still fast, {D['age']} of {D['limit']} laps · boxing now drops him into traffic")
    p_out = place(D, D["t1"], "real")
    pr["end_big"].set_text(f"P2 → P{p_out}")
    pr["end_big"].set_fontfamily([NUM, "DejaVu Sans"])            # Bahnschrift has no arrow
    pr["end_big"].set_color(WARN)
    pr["end_small"].set_text("boxed first of the leaders · out in traffic, three stops in all")

    times, segs = clip_times(D)
    frames, durs = [], []

    def grab():
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    for i, t in enumerate(times):
        sp = next(s for a, b, s in segs if a <= t <= b + 1e-9)
        draw(F, D, float(t), speed_x=sp)
        frames.append(grab())
        durs.append(1200 if i == 0 else round(1000 / FPS))
    for k in range(1, 9):
        draw(F, D, D["t1"], end=k / 8)
        frames.append(grab())
        durs.append(round(1000 / FPS))
    durs[-1] = 3500

    OUT.mkdir(parents=True, exist_ok=True)
    draw(F, D, D["pit_out"] + 2.0, speed_x=2)
    fig.savefig(OUT / "austria_call_still.png", dpi=100, facecolor=BG)
    sample = Image.new("RGB", (frames[0].width, frames[0].height * 4))
    for j, idx in enumerate(np.linspace(0, len(frames) - 1, 4).astype(int)):
        sample.paste(frames[idx], (0, frames[0].height * j))
    pal = sample.quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    path = OUT / "austria_call.gif"
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True, disposal=1)
    print(f"{path}: {len(q)} frames, {sum(durs) / 1000:.1f} s, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

"""Qatar 2025, lap 7: PACE boxes Piastri on the exact Safety Car lap; McLaren stayed out (animated GIF).

    python scripts/qatar_piastri_gif.py     # -> paper/figures/qatar_piastri_call.gif (+ still PNG)

Left, PACE: live mode on lap 7 immediately calls BOX (PIT_MEDIUM) as soon as the Safety Car is deployed.
Piastri pits from P1 ahead of Verstappen, banking a cheap SC stop under the 25-lap maximum stint rule.
Right, reality: McLaren keeps Piastri (and Norris) out while Verstappen and 15 other cars take the free SC
stop. Piastri later has to stop under green on lap 24 and loses the race win to Verstappen (P1 -> P2).

Every car is drawn where the position feed puts it. The one thing that did not happen is Piastri's pit-lane
run on the left: from the pit-entry divergence point on lap 7, he follows Verstappen's real lap-7 pit-lane
path and speed shifted by their 2.7 s gap. Same visual style as austria_gif.py and madrid_gif.py.
"""

from __future__ import annotations

import logging
import shutil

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
from pace_f1.settings import PROJECT_ROOT, SILVER_DIR

YEAR, RND, CAR, RIVAL, LAP = 2025, 23, "PIA", "VER", 7
OUT = PROJECT_ROOT / "assets"
DEMO_MEDIA = PROJECT_ROOT / "site" / "demo" / "media"

BG, PANEL, TRACK = "#0E1116", "#151A21", "#3A424E"
INK, MUTED, FAINT = "#F2F4F7", "#9AA3AF", "#5C6573"
PACE, TEAM = "#22C1AC", "#8A8F98"
FLAG, FLAG_INK = "#FFE27A", "#3A2E00"
WARN = "#FF7A45"
TYRE = {"MEDIUM": "#F2C200", "HARD": "#F4F4F4"}
CAR_DOT = "#6E7785"
FPS = 15

try:
    font_manager.fontManager.addfont("C:/Windows/Fonts/bahnschrift.ttf")
    NUM = "Bahnschrift"
except Exception:
    NUM = "DejaVu Sans"
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "figure.facecolor": BG})


def rot(xy: np.ndarray) -> np.ndarray:
    """Rotate Lusail 90 degrees so it lies landscape in the two side-by-side panels."""
    xy = np.asarray(xy, float)
    return np.stack([xy[..., 1], -xy[..., 0]], axis=-1)


def ease(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


# ---------------------------------------------------------------- data
def load():
    S, cl = race_samples(YEAR, RND)
    L = cl.length
    st = track_status(YEAR, RND)
    yel_t = float(st[st.status == "2"].t_s.iloc[0])
    sc_t = float(st[st.status == "4"].t_s.iloc[0])

    laps = pd.read_parquet(SILVER_DIR / "laps.parquet")
    laps = laps[(laps.year == YEAR) & (laps["round"] == RND) & (laps.session_id == "R")]
    ver_in = float(laps[(laps.driver_id == RIVAL) & (laps.lap_number == LAP)].pit_in_session_s.iloc[0])
    ver_out = float(laps[(laps.driver_id == RIVAL) & (laps.lap_number == LAP + 1)].pit_out_session_s.iloc[0])

    t0 = sc_t - 6.0
    t1 = ver_out + 20.0

    pos = pd.read_parquet(TEL / f"pos_{YEAR}_{RND:02d}.parquet")
    pos = pos[pos.t_s.between(t0 - 30, t1 + 40)].sort_values("t_s")
    tracks = {d: (p.t_s.to_numpy(), p[["x", "y"]].to_numpy(float) * XY_SCALE) for d, p in pos.groupby("driver_id")}

    # Where VER left the racing line on lap 7, and when PIA reached that same spot
    tv, xv = tracks[RIVAL]
    along_v, off_v = cl.project(xv)
    k = int(np.argmax((tv > sc_t + 15) & (off_v > 4.0) & (along_v > 0.85 * L))) - 1
    s_div, t_div_v = float(along_v[k]), float(tv[k])

    sp = S[(S.driver_id == CAR) & S.t_s.between(sc_t, sc_t + 70) & (S.lap == LAP)]
    t_div_p = float(np.interp(s_div, sp.s_m.to_numpy(), sp.t_s.to_numpy()))

    pit_dur = ver_out - t_div_v
    pia_out = t_div_p + pit_dur
    pit_path = xv[(tv >= t_div_v - 0.5) & (tv <= ver_out + 4.0)]

    # Cumulative distance run for every car (for accurate running order)
    prog = {}
    for d, (td, xyd) in tracks.items():
        g = S[(S.driver_id == d) & S.t_s.between(td[0], td[0] + 6)]
        if g.empty:
            continue
        s, _ = cl.project(xyd)
        step = np.diff(s)
        step = np.where(step < -L / 2, step + L, np.where(step > L / 2, step - L, step))
        lap0 = int(g.lap.iloc[0]) - (1 if (g.s_m.iloc[0] > L / 2 and s[0] < L / 2) else 0)
        prog[d] = (td, (lap0 - 1) * L + s[0] + np.r_[0.0, np.cumsum(step)])

    return dict(
        cl=cl,
        tracks=tracks,
        prog=prog,
        yel_t=yel_t,
        sc_t=sc_t,
        t_div_p=t_div_p,
        t_div_v=t_div_v,
        ver_in=ver_in,
        ver_out=ver_out,
        pia_out=pia_out,
        s_div=s_div,
        pit_path=pit_path,
        t0=t0,
        t1=t1,
    )


def at(track, t):
    tt, xy = track
    return np.array([np.interp(t, tt, xy[:, 0]), np.interp(t, tt, xy[:, 1])])


def pia_left(D, t):
    """Piastri in the PACE world: his own line to pit entry, then VER's L7 pit-lane run shifted to PIA's entry."""
    if t < D["t_div_p"]:
        return at(D["tracks"][CAR], t)
    return at(D["tracks"][RIVAL], D["t_div_v"] + (t - D["t_div_p"]))


def place(D, t, side):
    """Running position from cumulative distance run."""
    run = {d: float(np.interp(t, *p)) for d, p in D["prog"].items() if p[0][0] <= t <= p[0][-1]}
    if side == "pace" and t >= D["t_div_p"]:
        # Follows VER's pit-lane progress shifted by (t_div_v - t_div_p)
        tv_eq = D["t_div_v"] + (t - D["t_div_p"])
        run[CAR] = float(np.interp(tv_eq, *D["prog"][RIVAL]))
    return 1 + sum(v > run[CAR] + 3.0 for d, v in run.items() if d != CAR)


def clip_times(D):
    a = D["t_div_p"]
    segs = [
        (D["t0"], D["sc_t"] + 6, 3.0),
        (D["sc_t"] + 6, a - 6, 6.0),
        (a - 6, a + 10, 2.5),
        (a + 10, D["t1"], 5.0),
    ]
    out = []
    for lo, hi, sp in segs:
        out += list(np.arange(lo, hi, sp / FPS))
    return np.array(out + [D["t1"]]), segs


# ---------------------------------------------------------------- drawing
def chip(fig_or_ax, x, y, s, fc, tc, size=11, transform=None, ec="none"):
    kw = {"transform": transform} if transform is not None else {}
    return fig_or_ax.text(
        x, y, s, fontsize=size, fontfamily=NUM, fontweight="bold", color=tc, va="center", **kw,
        bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.5", fc=fc, ec=ec),
    )


def build(D):
    fig = plt.figure(figsize=(12, 6.75), dpi=100)
    cl = D["cl"]
    ring = rot(np.vstack([cl.xy, cl.xy[:1]]))
    pit = rot(D["pit_path"])
    full = (ring.min(0) - 55, ring.max(0) + 55)
    zoom = (pit.min(0) - 135, pit.max(0) + 135)

    panels = {}
    for side, x0 in (("pace", 0.015), ("real", 0.508)):
        ax = fig.add_axes([x0, 0.2, 0.477, 0.6])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks([]), ax.set_yticks([])
        ax.patch.set_alpha(0)
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, transform=ax.transAxes,
                                    boxstyle="round,pad=0,rounding_size=0.03", fc=PANEL, ec="none", zorder=0))
        glow, = ax.plot(*ring.T, color=FLAG, lw=10, alpha=0.0, solid_capstyle="round", zorder=1)
        ax.plot(*pit.T, color="#7A8594", lw=2.2, ls=(0, (3, 2)), zorder=1.5)
        ax.plot(*ring.T, color=TRACK, lw=5.5, solid_capstyle="round", zorder=2)

        others = ax.scatter([], [], s=32, color=CAR_DOT, linewidths=0, zorder=4)
        rival = ax.scatter([], [], s=48, color="#C9CED6", linewidths=0, zorder=5)
        rival_t = ax.annotate(RIVAL, (0, 0), xytext=(0, -13), textcoords="offset points", fontsize=8.5,
                              color=MUTED, ha="center", va="top", fontfamily=NUM, zorder=5)

        col = PACE if side == "pace" else INK
        trail, = ax.plot([], [], color=col, lw=3, alpha=0.45, solid_capstyle="round", zorder=6)
        ring_m = ax.scatter([], [], s=230, facecolors="none", edgecolors=col, linewidths=2.2, zorder=7)
        car = ax.scatter([], [], s=90, color=INK, edgecolors=BG, linewidths=1.2, zorder=8)
        lab = ax.annotate(CAR, (0, 0), xytext=(13, 0), textcoords="offset points", fontsize=12, color=col,
                          ha="left", va="center", fontfamily=NUM, fontweight="bold", zorder=8)
        tyre = ax.annotate("M", (0, 0), xytext=(48, 0), textcoords="offset points", fontsize=8,
                           color=TYRE["MEDIUM"], ha="center", va="center", fontfamily=NUM, fontweight="bold", zorder=8,
                           bbox=dict(boxstyle="circle,pad=0.3", fc="#20242B", ec=TYRE["MEDIUM"], lw=2.2))

        sc_badge = ax.text(0.5, 0.95, "SAFETY CAR", transform=ax.transAxes, ha="center", va="top", fontsize=12,
                           fontfamily=NUM, fontweight="bold", color=FLAG_INK, alpha=0, zorder=9,
                           bbox=dict(boxstyle="round,pad=0.38,rounding_size=0.5", fc=FLAG, ec="none", alpha=0))

        pos_t = ax.text(0.965, 0.93, "", transform=ax.transAxes, ha="right", va="top", fontsize=38,
                        fontfamily=NUM, fontweight="bold", color=col, zorder=9)
        ax.text(0.965, 0.75, "RUNNING", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED,
                zorder=9)

        card = FancyBboxPatch((0.035, 0.04), 0.93, 0.27, transform=ax.transAxes,
                              boxstyle="round,pad=0,rounding_size=0.03", fc=BG, ec="#2B313A", lw=1.2, alpha=0, zorder=8.5)
        ax.add_patch(card)
        end_big = ax.text(0.5, 0.20, "", transform=ax.transAxes, ha="center", va="center", fontsize=29,
                          fontfamily=NUM, fontweight="bold", color=col, alpha=0, zorder=9)
        end_small = ax.text(0.5, 0.09, "", transform=ax.transAxes, ha="center", va="center", fontsize=10.5,
                            color=MUTED, alpha=0, zorder=9)
        panels[side] = dict(ax=ax, glow=glow, others=others, rival=rival, rival_t=rival_t, trail=trail, ring=ring_m,
                            car=car, lab=lab, tyre=tyre, sc_badge=sc_badge, pos=pos_t, card=card,
                            end_big=end_big, end_small=end_small)

    # Headers
    chip(fig, 0.022, 0.905, "PACE", PACE, BG, size=17)
    pace_call = fig.text(0.115, 0.905, "", fontsize=15, fontfamily=NUM, fontweight="bold", va="center")
    chip(fig, 0.515, 0.905, "REALITY", "#2B313A", INK, size=17)
    real_call = fig.text(0.637, 0.905, "", fontsize=15, fontfamily=NUM, fontweight="bold", va="center")

    # Why strip above maps
    y = 0.835
    why_left = fig.text(0.022, y, "25-LAP STINT CAP  ·  CHEAP SC STOP ON L7  ·  2×25 LAPS TO FINISH",
                        fontsize=9.6, fontfamily=[NUM, "DejaVu Sans"], fontweight="bold", color=PACE, va="center", alpha=0)
    why_right = fig.text(0.515, y, "16 OF 20 CARS BOX ON L7  ·  MCLAREN STAYS OUT",
                         fontsize=9.6, fontfamily=[NUM, "DejaVu Sans"], fontweight="bold", color=WARN, va="center", alpha=0)

    clock = fig.text(0.985, 0.915, "", fontsize=24, fontfamily=NUM, fontweight="bold", ha="right", va="center")
    clock_s = fig.text(0.985, 0.865, "", fontsize=8.5, color=MUTED, ha="right", va="center")
    fig.text(0.015, 0.975, "QATAR 2025 · LAP 7 · PIASTRI LEADS (P1) UNDER SAFETY CAR",
             fontsize=10, fontfamily=NUM, color=MUTED, va="center")

    # Timeline relative to SC deployment
    tl = fig.add_axes([0.04, 0.06, 0.92, 0.08])
    tl.set_facecolor(BG)
    for sp in tl.spines.values():
        sp.set_visible(False)
    tl.set_yticks([])
    o = D["sc_t"]
    lo, hi = D["t0"] - o, D["t1"] - o
    tl.set_xlim(lo, hi), tl.set_ylim(0, 1)
    ticks = list(range(0, int(hi) + 1, 15))
    tl.set_xticks(ticks)
    tl.set_xticklabels([f"+{v} s" if v else "SC" for v in ticks], fontsize=8, color=FAINT, fontfamily=NUM)
    tl.tick_params(length=0, pad=2)
    tl.add_patch(FancyBboxPatch((lo, 0.3), hi - lo, 0.14, boxstyle="round,pad=0,rounding_size=0.07",
                                fc="#262C35", ec="none", mutation_aspect=0.15))
    tl.add_patch(FancyBboxPatch((0, 0.3), hi, 0.14, boxstyle="round,pad=0,rounding_size=0.07",
                                fc=FLAG, ec="none", mutation_aspect=0.15, alpha=0.80))

    events = [
        (0.0, FLAG, "s", "Safety Car · PACE: BOX"),
        (D["t_div_p"] - o, PACE, "D", "PIA pit entry"),
        (D["pia_out"] - o, PACE, "^", "PACE rejoins ahead of VER"),
    ]
    for x, c, mk, txt in events:
        tl.plot(x, 0.37, marker=mk, ms=8.5, color=c, mec=BG, mew=1, zorder=4)
        tl.text(x, 0.78, txt, ha="left" if x == 0.0 else "center", va="center",
                fontsize=8.5, color=c, fontfamily=NUM, zorder=4)
    head, = tl.plot([lo, lo], [0.18, 0.56], color=INK, lw=2, zorder=5)
    done = tl.add_patch(FancyBboxPatch((lo, 0.3), 0.0, 0.14, boxstyle="round,pad=0,rounding_size=0.07",
                                       fc="#FFFFFF", ec="none", alpha=0.18, mutation_aspect=0.15, zorder=3))
    speed = tl.text(hi, -0.35, "", ha="right", va="center", fontsize=8, color=FAINT, fontfamily=NUM)

    return dict(fig=fig, panels=panels, pace_call=pace_call, real_call=real_call,
                why_left=why_left, why_right=why_right, clock=clock, clock_s=clock_s,
                head=head, done=done, speed=speed, full=full, zoom=zoom, lo=lo)


def camera(F, ax, t, D, side):
    a = D["t_div_p"]
    # Mirror austria_gif.py: zoom into pit lane on the boxing side (PACE); keep full track on the staying-out side (REALITY)
    u = 0.0 if side == "real" else ease((t - (a - 5.0)) / 4.5) * (1 - ease((t - (D["pia_out"] + 5.0)) / 5.5))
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
    sc_on = t >= D["sc_t"]
    for side, P in F["panels"].items():
        camera(F, P["ax"], t, D, side)
        xy = {d: rot(at(tr, t)) for d, tr in D["tracks"].items() if tr[0][0] <= t <= tr[0][-1]}
        me = rot(pia_left(D, t)) if side == "pace" else xy[CAR]
        P["others"].set_offsets(np.array([v for d, v in xy.items() if d not in (CAR, RIVAL)]))
        if RIVAL in xy:
            P["rival"].set_offsets([xy[RIVAL]])
            P["rival_t"].xy = tuple(xy[RIVAL])
            ver_pit = D["t_div_v"] <= t <= D["ver_out"]
            P["rival_t"].set_text(f"{RIVAL} · PIT" if ver_pit else RIVAL)
            P["rival_t"].set_color(WARN if (side == "real" and ver_pit) else MUTED)

        past = np.arange(max(D["t0"], t - 3.0), t, 0.12)
        tr = np.array([rot(pia_left(D, q)) if side == "pace" else rot(at(D["tracks"][CAR], q)) for q in past]) \
            if len(past) > 1 else np.empty((0, 2))
        P["trail"].set_data(*(tr.T if len(tr) else ([], [])))
        for k in ("car", "ring"):
            P[k].set_offsets([me])
        P["lab"].xy = P["tyre"].xy = tuple(me)
        in_pit = side == "pace" and D["t_div_p"] <= t <= D["pia_out"]
        P["lab"].set_text(f"{CAR} · PIT" if in_pit else CAR)
        P["tyre"].set_position((80 if in_pit else 48, 0))
        fresh = side == "pace" and t >= D["t_div_p"] + 16.0
        P["tyre"].set_text("M*" if fresh else "M")
        P["tyre"].set_color(PACE if fresh else TYRE["MEDIUM"])
        P["tyre"].get_bbox_patch().set_edgecolor(PACE if fresh else TYRE["MEDIUM"])

        P["glow"].set_alpha(0.24 if sc_on else 0.0)
        P["sc_badge"].set_alpha(1.0 if sc_on else 0.0)
        P["sc_badge"].get_bbox_patch().set_alpha(0.95 if sc_on else 0.0)

        p = place(D, t, side)
        P["pos"].set_text(f"P{p}")
        P["pos"].set_color(PACE if side == "pace" else INK)

        P["end_big"].set_alpha(end), P["end_small"].set_alpha(end), P["card"].set_alpha(0.94 * end)

    # Dynamic call badges
    if sc_on:
        F["pace_call"].set_text("BOX · MEDIUM")
        F["pace_call"].set_color(BG)
        F["pace_call"].set_bbox(dict(boxstyle="round,pad=0.35,rounding_size=0.5", fc=PACE, ec="none"))
        F["real_call"].set_text("STAY OUT")
        F["real_call"].set_color(INK)
        F["real_call"].set_bbox(dict(boxstyle="round,pad=0.35,rounding_size=0.5", fc="#4A515C", ec="none"))
    else:
        F["pace_call"].set_text("GREEN · STAY")
        F["pace_call"].set_color(MUTED)
        F["pace_call"].set_bbox(dict(boxstyle="round,pad=0.35,rounding_size=0.5", fc="#1F242D", ec="none"))
        F["real_call"].set_text("GREEN · STAY")
        F["real_call"].set_color(MUTED)
        F["real_call"].set_bbox(dict(boxstyle="round,pad=0.35,rounding_size=0.5", fc="#1F242D", ec="none"))

    w_alpha = ease((t - (D["sc_t"] + 1.0)) / 2.5)
    F["why_left"].set_alpha(w_alpha)
    F["why_right"].set_alpha(ease((t - (D["t_div_p"] - 2.0)) / 2.5))

    dt = t - D["sc_t"]
    F["clock"].set_text(f"{'+' if dt >= 0 else '-'}{abs(dt):.1f} s")
    F["clock_s"].set_text("since Safety Car" if dt >= 0 else "before Safety Car")
    F["head"].set_xdata([dt, dt])
    F["done"].set_width(max(0.0, dt - F["lo"]))
    F["done"].set_visible(dt - F["lo"] > 0.5)
    F["speed"].set_text("" if end else f"PLAYING {speed_x:.1f}x")


def main() -> None:
    D = load()
    p_pace_end = place(D, D["t1"], "pace")
    p_real_end = place(D, D["t1"], "real")
    print(f"SC={D['sc_t']:.1f}s, PIA div={D['t_div_p']:.1f}s (+{D['t_div_p']-D['sc_t']:.1f}s), "
          f"PIA pit_out={D['pia_out']:.1f}s, VER pit_out={D['ver_out']:.1f}s, "
          f"end pos pace=P{p_pace_end}, real=P{p_real_end}")
    F = build(D)
    fig = F["fig"]
    pl, pr = F["panels"]["pace"], F["panels"]["real"]
    pl["end_big"].set_text("+3.1 pts · FREE SC STOP")
    pl["end_small"].set_fontsize(9.2)
    pl["end_small"].set_text("boxed on exact SC lap · rejoins ahead of VER (P2 behind unstopped NOR)")
    pr["end_big"].set_text("P1 → P2")
    pr["end_big"].set_fontfamily([NUM, "DejaVu Sans"])
    pr["end_big"].set_color(WARN)
    pr["end_small"].set_fontsize(9.4)
    pr["end_small"].set_text("stayed out as 16 cars took a free SC stop · lost win on L24 green stop")

    times, segs = clip_times(D)
    frames, durs = [], []

    def grab():
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    for i, t in enumerate(times):
        sp = next(s for a, b, s in segs if a <= t <= b + 1e-9)
        draw(F, D, float(t), speed_x=sp)
        frames.append(grab())
        durs.append(1000 if i == 0 else round(1000 / FPS))
    for k in range(1, 9):
        draw(F, D, D["t1"], end=k / 8)
        frames.append(grab())
        durs.append(round(1000 / FPS))
    durs[-1] = 3500

    OUT.mkdir(parents=True, exist_ok=True)
    DEMO_MEDIA.mkdir(parents=True, exist_ok=True)
    # Save crisp mid-pit still frame (PIA entering pit lane while Reality stays out)
    draw(F, D, D["t_div_p"] + 9.0, speed_x=2.0)
    still_path = OUT / "qatar_piastri_call_still.png"
    fig.savefig(still_path, dpi=100, facecolor=BG)
    shutil.copy2(still_path, DEMO_MEDIA / still_path.name)

    # Save end-card still for quick visual verification
    draw(F, D, D["t1"], end=1.0)
    end_still = OUT / "qatar_piastri_call_end.png"
    fig.savefig(end_still, dpi=100, facecolor=BG)

    sample = Image.new("RGB", (frames[0].width, frames[0].height * 4))
    for j, idx in enumerate(np.linspace(0, len(frames) - 1, 4).astype(int)):
        sample.paste(frames[idx], (0, frames[0].height * j))
    pal = sample.quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    path = OUT / "qatar_piastri_call.gif"
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True, disposal=1)
    shutil.copy2(path, DEMO_MEDIA / path.name)
    print(f"{path}: {len(q)} frames, {sum(durs) / 1000:.1f} s, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

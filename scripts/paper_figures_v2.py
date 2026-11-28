"""The preprint's five figures, redrawn to be read at a glance (2026-11-26, author: "less text, more visual").

    python scripts/paper_figures_v2.py

Same data as `paper_figures_live.py` (which it replaces for the paper) and the same file names in paper/figures/,
so the LaTeX needs no change: harness, window, compare, sc_timing, live_qatar (PDF for the paper, PNG for the Doc).

Visual language, kept in every figure:
* one colour per caller: PACE teal, StratLab blue, the team neutral grey (validated with the dataviz palette
  checker, light surface, all pairs: CVD 15.9, normal vision 16.6). No team colours and no logos.
* tyres drawn as tyres, in the usual compound colours (soft red, medium yellow, hard white); flags as yellow bands.
* numbers big, in a condensed timing-screen face (Bahnschrift, Windows); words short; captions carry the detail.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge

from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT, SILVER_DIR

OUT = PROJECT_ROOT / "paper" / "figures"
BENCH = ARTIFACT_DIR / "bench"

# ---------------------------------------------------------------- style
PACE, SL, TEAM = "#0B8F80", "#2A78D6", "#8A8F98"
PACE_BG, SL_BG, PEOPLE_BG = "#E3F3F1", "#E6EFFA", "#F0F1F3"
INK, MUTED, GRID, PAPER = "#14181F", "#5F6672", "#E3E6EA", "#FFFFFF"
FLAG, FLAG_INK = "#FFE27A", "#6B5200"
GREEN = "#1E8E4A"
TYRE = {"SOFT": "#E2322B", "MEDIUM": "#F2C200", "HARD": "#F4F4F4"}
RAMP = ["#0d366b", "#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb"]   # dataviz blue, dark -> light

_BAHN = Path("C:/Windows/Fonts/bahnschrift.ttf")
if _BAHN.exists():
    font_manager.fontManager.addfont(str(_BAHN))
    NUM = "Bahnschrift"
else:                                                       # any condensed sans will do
    NUM = "DejaVu Sans"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": GRID, "xtick.color": MUTED,
    "ytick.color": INK, "text.color": INK, "axes.labelcolor": MUTED, "legend.frameon": False,
    "axes.titleweight": "bold", "figure.facecolor": PAPER, "savefig.facecolor": PAPER,
})


def big(ax, x, y, s, size=13, color=INK, **kw):
    """A number or headline in the timing-screen face."""
    return ax.text(x, y, s, fontfamily=NUM, fontsize=size, fontweight="bold", color=color, **kw)


def pill(ax, x, y, s, fc, tc="white", size=7, ha="left", va="center", transform=None, pad=0.28):
    return ax.text(x, y, s, fontfamily=NUM, fontsize=size, fontweight="bold", color=tc, ha=ha, va=va,
                   transform=transform or ax.transData,
                   bbox=dict(boxstyle=f"round,pad={pad},rounding_size=0.6", fc=fc, ec="none"), zorder=6)


def tyre(ax, x, y, compound, s=90, z=5):
    """A tyre seen from the side: dark rubber, the compound's coloured band, dark rim."""
    ax.scatter([x], [y], s=s, color=INK, zorder=z, linewidths=0)
    ax.scatter([x], [y], s=s * 0.55, color=TYRE[compound], zorder=z + 0.1, linewidths=0)
    ax.scatter([x], [y], s=s * 0.28, color="#2B3038", zorder=z + 0.2, linewidths=0)


def save(fig, name: str) -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.04, dpi=240)
    plt.close(fig)
    return f"{name}: written"


def boot(x: np.ndarray, n: int = 4000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ---------------------------------------------------------------- Figure 1: the harness
def _icon(ax, kind, cx, cy, r, color):
    """Simple drawn icons (no images, no logos)."""
    lw = 1.6
    if kind == "tower":                     # a timing tower: rows of times
        for i, w in enumerate([0.95, 0.8, 0.7, 0.55]):
            yy = cy + r * (0.55 - i * 0.37)
            ax.add_patch(FancyBboxPatch((cx - r * 0.75, yy - r * 0.11), r * 1.5 * w, r * 0.22,
                                        boxstyle="round,pad=0,rounding_size=0.03", fc=color, ec="none",
                                        alpha=1 - i * 0.18, zorder=4))
    elif kind == "watch":                   # stopwatch
        ax.add_patch(Circle((cx, cy - r * 0.08), r * 0.78, fc="white", ec=color, lw=lw * 1.3, zorder=4))
        ax.add_patch(Rectangle((cx - r * 0.14, cy + r * 0.72), r * 0.28, r * 0.2, fc=color, ec="none", zorder=4))
        ax.add_patch(Wedge((cx, cy - r * 0.08), r * 0.62, 30, 90, fc=color, ec="none", alpha=0.35, zorder=4))
        ax.plot([cx, cx + r * 0.42], [cy - r * 0.08, cy + r * 0.2], color=INK, lw=lw, zorder=5,
                solid_capstyle="round")
    elif kind == "agent":                   # one master, four helpers
        pts = [(-0.62, 0.42), (0.62, 0.42), (-0.62, -0.5), (0.62, -0.5)]
        for dx, dy in pts:
            ax.plot([cx, cx + dx * r], [cy, cy + dy * r], color=color, lw=1.1, zorder=3)
            ax.add_patch(Circle((cx + dx * r, cy + dy * r), r * 0.2, fc="white", ec=color, lw=1.3, zorder=4))
        ax.add_patch(Circle((cx, cy), r * 0.36, fc=color, ec="none", zorder=4))
    elif kind == "shield":                  # checker
        h = r * 0.95
        ax.add_patch(Polygon([(cx - h * 0.7, cy + h * 0.6), (cx, cy + h * 0.85), (cx + h * 0.7, cy + h * 0.6),
                              (cx + h * 0.6, cy - h * 0.25), (cx, cy - h * 0.9), (cx - h * 0.6, cy - h * 0.25)],
                             closed=True, fc=color, ec="none", zorder=4))
        ax.plot([cx - h * 0.32, cx - h * 0.06, cx + h * 0.36], [cy, cy - h * 0.28, cy + h * 0.3], color="white",
                lw=2.2, zorder=5, solid_capstyle="round", solid_joinstyle="round")
    elif kind == "card":                    # review card
        ax.add_patch(FancyBboxPatch((cx - r * 0.62, cy - r * 0.8), r * 1.24, r * 1.6,
                                    boxstyle="round,pad=0,rounding_size=0.06", fc="white", ec=color, lw=lw,
                                    zorder=4))
        ax.add_patch(Rectangle((cx - r * 0.42, cy + r * 0.38), r * 0.5, r * 0.18, fc=color, ec="none", zorder=5))
        for i in range(3):
            ax.plot([cx - r * 0.42, cx + r * 0.42], [cy + r * (0.02 - i * 0.28)] * 2, color=color, lw=1.1,
                    alpha=0.6, zorder=5)
    elif kind == "person":                  # the expert
        ax.add_patch(Circle((cx, cy + r * 0.38), r * 0.3, fc=color, ec="none", zorder=4))
        ax.add_patch(Wedge((cx, cy - r * 0.62), r * 0.68, 0, 180, fc=color, ec="none", zorder=4))


def harness() -> str:
    W, H = 6.6, 2.55
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    y0 = 1.12
    # stage bands
    bands = [(0.08, 2.15, PACE_BG, "1", "GRADE", PACE), (2.27, 4.92, SL_BG, "2", "EXPLAIN", SL),
             (5.04, 6.52, PEOPLE_BG, "3", "REVIEW", INK)]
    for x0, x1, bg, n, name, c in bands:
        ax.add_patch(FancyBboxPatch((x0, 0.18), x1 - x0, 1.5, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=bg, ec="none", zorder=1))
        big(ax, x0 + 0.12, 0.34, n, size=12, color=c, va="center")
        ax.text(x0 + 0.3, 0.34, name, fontfamily=NUM, fontsize=8.5, color=c, va="center")
    nodes = [  # x, icon, colour, title, sub
        (0.62, "tower", TEAM, "Race data", "known at the time"),
        (1.62, "watch", PACE, "Simulator", "grades · no AI"),
        (2.95, "agent", SL, "Agent", "master + 4 helpers"),
        (3.88, "shield", SL, "Checker", "a 2nd model"),
        (4.62, "card", SL, "Card", "explorer"),
        (5.78, "person", INK, "Expert", "labels · skill packs"),
    ]
    r = 0.3
    for x, kind, c, title, sub in nodes:
        _icon(ax, kind, x, y0 + 0.08, r, c)
        ax.text(x, y0 - 0.4, title, ha="center", fontsize=8.5, fontweight="bold", color=INK)
        if sub:
            ax.text(x, y0 - 0.57, sub, ha="center", fontsize=6.8, color=MUTED)
    # flow arrows
    for a, b in [(0.62, 1.62), (1.62, 2.95), (2.95, 3.88), (3.88, 4.62), (4.62, 5.78)]:
        ax.add_patch(FancyArrowPatch((a + 0.36, y0 + 0.08), (b - 0.36, y0 + 0.08), arrowstyle="-|>",
                                     mutation_scale=9, lw=1.3, color=INK, zorder=3))
    pill(ax, 2.285, y0 + 0.36, "GRADE LOCKED", PACE, size=6.3, ha="center")
    # feedback loops (dashed), over the top
    for x_to, yy, txt in [(1.62, 2.36, "simulator fix → new version, full rerun"),
                          (2.95, 2.0, "new skill packs, through the gate")]:
        ax.plot([5.78, 5.78, x_to, x_to], [y0 + 0.45, yy, yy, y0 + 0.47], color=MUTED, lw=1.1, ls=(0, (3, 2)),
                zorder=2)
        ax.add_patch(FancyArrowPatch((x_to, y0 + 0.62), (x_to, y0 + 0.44), arrowstyle="-|>", mutation_scale=8,
                                     lw=1.1, color=MUTED, zorder=2))
        ax.text((x_to + 5.78) / 2, yy + 0.05, txt, ha="center", va="bottom", fontsize=6.6, color=MUTED,
                bbox=dict(fc=PAPER, ec="none", pad=0.6))
    return fig


def harness_fig() -> str:
    return save(harness(), "harness")


# ---------------------------------------------------------------- Figure 2: the pit-window planner
def window() -> str:
    cases = [("2025_23_NOR_7", "QATAR", "LAP 7", ("SAFETY CAR", FLAG, FLAG_INK)),
             ("2025_4_NOR_30", "BAHRAIN", "LAP 30", ("GREEN", GREEN, "white"))]
    data = [(json.loads((BENCH / "window" / f"{k}.json").read_text()), *rest) for k, *rest in cases
            if (BENCH / "window" / f"{k}.json").exists()]
    if not data:
        return "window: no planner runs"
    fig, axes = plt.subplots(1, len(data), figsize=(6.6, 2.35), gridspec_kw={"wspace": 0.18})
    for ax, (r, race, lap, (flag, fc, tc)) in zip(np.atleast_1d(axes), data):
        opts = [o for o in r["options"] if o["stop_lap"]]
        comps = [c for c in ("SOFT", "MEDIUM", "HARD") if any(o["compound"] == c for o in opts)]
        laps = sorted({o["stop_lap"] for o in opts})
        wbar = 0.7 / len(comps)
        top = max(o["loss_vs_best"] + 2 * o["se"] for o in opts)
        team = next((o for o in r["options"] if "team's" in o["plan"]), None)
        if team is not None:
            top = max(top, team["loss_vs_best"])
        for o in opts:
            j = comps.index(o["compound"])
            x = o["stop_lap"] + (j - (len(comps) - 1) / 2) * wbar
            v = o["loss_vs_best"]
            if v > 0.05:
                ax.add_patch(FancyBboxPatch((x - wbar * 0.42, 0), wbar * 0.84, v,
                                            boxstyle=f"round,pad=0,rounding_size={wbar * 0.3}",
                                            fc=TYRE[o["compound"]], ec=INK if o["compound"] == "HARD" else "none",
                                            lw=0.6, zorder=3, mutation_aspect=top / 8))
                ax.plot([x, x], [v - 2 * o["se"], v + 2 * o["se"]], color=INK, lw=0.7, zorder=4, alpha=0.7)
        best = min(opts, key=lambda o: o["loss_vs_best"])
        tyre(ax, best["stop_lap"], top * 0.06, best["compound"], s=120)
        pill(ax, best["stop_lap"], top * 0.24, "BOX", PACE, size=8, ha="center")
        if team is not None:
            tx = team["stop_lap"] if team["stop_lap"] and team["stop_lap"] <= max(laps) else max(laps) + 1.4
            if tx != team["stop_lap"]:
                ax.add_patch(FancyBboxPatch((tx - 0.3, 0), 0.6, team["loss_vs_best"],
                                            boxstyle="round,pad=0,rounding_size=0.15", fc="none", ec=TEAM, lw=1.2,
                                            ls=(0, (3, 2)), zorder=3, mutation_aspect=top / 8))
                label = "TEAM\nstays out"
            else:
                label = "TEAM"
            ax.annotate(f"{label}\n−{team['loss_vs_best']:.1f}", (tx, team["loss_vs_best"]), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7, color=MUTED)
        ax.set_xlim(min(laps) - 0.9, max(laps) + 2.3)
        ax.set_ylim(0, top * 1.32)
        ax.set_xticks(laps[::2] if len(laps) > 6 else laps)
        ax.tick_params(axis="x", length=0, labelsize=7.5)
        ax.tick_params(axis="y", length=0, labelsize=7.5, colors=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines["bottom"].set_color(INK)
        big(ax, 0.0, 1.07, race, size=12, transform=ax.transAxes, va="bottom")
        big(ax, 0.30 if race == "QATAR" else 0.36, 1.07, lap, size=12, color=MUTED, transform=ax.transAxes,
                va="bottom")
        pill(ax, 1.0, 1.12, flag, fc, tc, size=7, ha="right", transform=ax.transAxes)
        ax.set_xlabel("stop on lap", fontsize=7.5)
    np.atleast_1d(axes)[0].set_ylabel("points lost", fontsize=7.5)
    handles = [Line2D([], [], ls="", marker="s", ms=7, mfc=TYRE[c], mec=INK if c == "HARD" else TYRE[c])
               for c in ("MEDIUM", "HARD")]
    np.atleast_1d(axes)[-1].legend(handles, ["medium", "hard"], loc="upper left", ncol=2, fontsize=7,
                                   handletextpad=0.3, bbox_to_anchor=(0.0, 1.0))
    return save(fig, "window")


# ---------------------------------------------------------------- Figure 3: points lost per call
def compare_table() -> pd.DataFrame | None:
    f = BENCH / "stratlab_2025" / "points.jsonl"
    if not f.exists():
        return None
    d = pd.read_json(f, lines=True)
    g = d[(d.match == "own") & (d.grade != "abstained") & d.team_info.isna()]
    w = g.pivot_table(index=["round", "driver_id", "lap"], columns="mode",
                      values=["team_loss_mean", "pace_loss_mean", "pace_live_loss_mean", "stratlab_loss_mean"],
                      aggfunc="first").dropna()
    return pd.DataFrame({"team": w[("team_loss_mean", "nollm")], "pace": w[("pace_loss_mean", "nollm")],
                         "pace_live": w[("pace_live_loss_mean", "nollm")],
                         "sl_nollm": w[("stratlab_loss_mean", "nollm")], "sl_llm": w[("stratlab_loss_mean", "llm")]})


def compare() -> str:
    t = compare_table()
    if t is None or t.empty:
        return "compare: no scored points"
    rows = [("pace", "PACE review", PACE, True), ("pace_live", "PACE live", PACE, False),
            ("sl_llm", "StratLab + LLM", SL, False), ("team", "The team", TEAM, False),
            ("sl_nollm", "StratLab", SL, False)]
    fig, ax = plt.subplots(figsize=(5.0, 2.15))
    xmax = 0.72
    for y, (k, name, c, solid) in enumerate(rows):
        m = t[k].mean()
        lo, hi = boot(t[k].to_numpy())
        h = 0.56
        ax.add_patch(FancyBboxPatch((0, y - h / 2), m, h, boxstyle="round,pad=0,rounding_size=0.012",
                                    fc=c if solid or k in ("pace_live", "sl_llm", "team") else "white",
                                    ec=c, lw=1.4, zorder=3, mutation_aspect=18))
        ax.plot([lo, hi], [y, y], color=INK, lw=0.9, zorder=4, alpha=0.55)
        ax.plot([lo, lo], [y - 0.1, y + 0.1], color=INK, lw=0.9, zorder=4, alpha=0.55)
        ax.plot([hi, hi], [y - 0.1, y + 0.1], color=INK, lw=0.9, zorder=4, alpha=0.55)
        big(ax, max(hi, m) + 0.02, y, f"{m:.2f}", size=13 if k.startswith("pace") else 11,
            color=INK if k.startswith("pace") else MUTED, va="center")
        ax.text(-0.015, y, name, ha="right", va="center", fontsize=8.5,
                fontweight="bold" if k.startswith("pace") else "normal", color=INK)
    ax.set_xlim(0, xmax)
    ax.set_ylim(len(rows) - 0.4, -0.55)
    ax.set_yticks([])
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.tick_params(axis="x", length=0, labelsize=7.5)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(f"points lost per call  ·  lower is better  ·  {len(t)} calls, 2025", fontsize=7.5)
    return save(fig, "compare")


# ---------------------------------------------------------------- Figure 4: who boxes under the flag
def _episodes(d: pd.DataFrame) -> list[dict]:
    rows = []
    for (rnd, drv), g in d.groupby(["round", "driver"]):
        g = g.sort_values("lap")
        cur = None
        for r in g.itertuples(index=False):
            if r.neutral and cur is None:
                cur = {"round": rnd, "driver": drv, "a": r.lap, "b": r.lap, "sc": "4" in r.status}
            elif r.neutral:
                cur["b"] = r.lap
                cur["sc"] = cur["sc"] or "4" in r.status
            elif cur:
                rows.append(cur)
                cur = None
        if cur:
            rows.append(cur)
    return rows


def sc_episodes() -> list[dict]:
    d = pd.read_json(BENCH / "when_to_pit_2025" / "laps.jsonl", lines=True)
    names = {4: "Bahrain", 7: "Imola", 9: "Barcelona", 10: "Canada", 23: "Qatar"}
    keep = {(4, "ANT"), (4, "NOR"), (7, "PIA"), (9, "VER"), (10, "BEA"), (23, "NOR"), (23, "PIA"), (23, "VER")}
    raw = sorted((e for e in _episodes(d) if (e["round"], e["driver"]) in keep),
                 key=lambda e: (e["round"], e["driver"], e["a"]))
    runs: list[dict] = []
    for e in raw:
        if runs and (runs[-1]["round"], runs[-1]["driver"]) == (e["round"], e["driver"]) and e["a"] <= runs[-1]["b"] + 2:
            runs[-1]["b"], runs[-1]["sc"] = e["b"], runs[-1]["sc"] or e["sc"]
        else:
            runs.append(dict(e))
    eps = []
    for e in runs:
        g = d[(d["round"] == e["round"]) & (d.driver == e["driver"])].set_index("lap")
        w = g.loc[e["a"]: e["b"] + 1]
        team = next((int(k) for k, r in w.iterrows() if r.team_stops_now), None)
        if team is None and e["round"] != 23:
            continue
        first = (lambda col, w=w: next((int(k) for k, r in w.iterrows() if pd.notna(r[col]) and bool(r[col])), None))
        live = next((int(k) for k, r in w.iterrows() if str(r.pace_call).startswith("PIT_")), None)
        eps.append({**e, "team": team, "live": live, "sl0": first("nollm_pits"), "sl1": first("llm_pits"),
                    "label": f"{names.get(e['round'], e['round'])} {e['driver']}"})
    return eps


def sc_timing() -> str:
    if not (BENCH / "when_to_pit_2025" / "laps.jsonl").exists():
        return "sc_timing: no laps.jsonl"
    eps = sc_episodes()
    n = len(eps)
    fig, ax = plt.subplots(figsize=(5.0, 0.3 * n + 0.95))
    marks = [("team", "The team", TEAM, "D", True), ("live", "PACE live", PACE, "o", True),
             ("sl1", "StratLab + LLM", SL, "s", True), ("sl0", "StratLab", SL, "^", False)]
    off = {"team": -0.24, "live": -0.08, "sl1": 0.08, "sl0": 0.24}
    for y, e in enumerate(eps):
        width = min(e["b"] - e["a"] + 1, 5.0)
        ax.add_patch(FancyBboxPatch((-0.45, y - 0.38), width - 0.1, 0.76, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=FLAG, ec="none", zorder=0, mutation_aspect=0.6))
        ax.text(-0.75, y, "SC" if e["sc"] else "VSC", ha="right", va="center", fontfamily=NUM, fontsize=7,
                fontweight="bold", color=FLAG_INK)
        for k, _, c, mk, filled in marks:
            v = e[k]
            if v is None:
                ax.plot(5.85, y + off[k], mk, ms=5.2, mfc="white", mec=c, mew=1.1, zorder=3)
            else:
                ax.plot(v - e["a"], y + off[k], mk, ms=6.2, mfc=c if filled else "white", mec=c if not filled else "white",
                        mew=1.1 if not filled else 0.8, zorder=3)
    ax.axvline(5.35, color=GRID, lw=1.0)
    ax.set_yticks(range(n), [e["label"] + (" *" if e["team"] is None else "") for e in eps], fontsize=8)
    ax.set_xticks([0, 1, 2, 3, 4, 5.85], ["flag", "+1", "+2", "+3", "+4", "never"], fontsize=7.5)
    ax.tick_params(length=0)
    ax.tick_params(axis="y", pad=26)
    ax.set_xlim(-0.6, 6.3)
    ax.set_ylim(n - 0.5, -0.6)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("lap of the first BOX call, after the flag comes out", fontsize=7.5)
    ax.legend([Line2D([], [], ls="", marker=mk, ms=6, mfc=c if f else "white", mec=c, mew=1.1)
               for _, _, c, mk, f in marks], [lab for _, lab, _, _, _ in marks], ncol=4, loc="lower center",
              bbox_to_anchor=(0.45, 1.0), fontsize=7.5, handletextpad=0.2, columnspacing=1.1)
    return save(fig, "sc_timing")


# ---------------------------------------------------------------- Figure 5: the race strip
def live_qatar() -> str:
    f = BENCH / "when_to_pit_2025" / "laps.jsonl"
    if not f.exists():
        return "live_qatar: no laps.jsonl"
    d = pd.read_json(f, lines=True)
    g = d[(d["round"] == 23) & (d.driver == "NOR")].sort_values("lap").set_index("lap")
    T = int(g.index.max())
    st = pd.read_parquet(SILVER_DIR / "stints.parquet")
    st = st[(st.year == 2025) & (st["round"] == 23) & (st.session_id == "R") & (st.driver_id == "NOR")].sort_values("start_lap")
    rows = [("PACE live", g.pace_plan, PACE), ("StratLab + LLM", g.llm_plan, SL), ("The team", g.team_next_stop, TEAM)]
    fig, ax = plt.subplots(figsize=(6.6, 1.95))
    cell = lambda v: RAMP[min(int(v // 3), len(RAMP) - 1)] if v >= 1 else None
    for i, (name, plan, c) in enumerate(rows):
        y = i
        for lap in range(1, T + 1):
            v = plan.get(lap, np.nan)
            if pd.isna(v):
                continue
            k = v - lap
            if k <= 0:                    # box this lap
                ax.add_patch(FancyBboxPatch((lap - 0.45, y - 0.36), 0.9, 0.72, boxstyle="round,pad=0,rounding_size=0.2",
                                            fc=c, ec="none", zorder=3))
                ax.plot(lap, y, "o", ms=2.6, color="white", zorder=4)
            else:
                ax.add_patch(Rectangle((lap - 0.5, y - 0.3), 1.0, 0.6, fc=cell(k), ec=PAPER, lw=0.5, zorder=2))
        ax.text(-0.6, y, name, ha="right", va="center", fontsize=8,
                fontweight="bold" if name.startswith("PACE") else "normal")
    # the flag and the tyres, on a track row above
    sc = g[g.neutral].index
    ytop = -1.05
    ax.plot([0.5, T + 0.5], [ytop, ytop], color=GRID, lw=3, solid_capstyle="round", zorder=1)
    if len(sc):
        ax.add_patch(FancyBboxPatch((sc.min() - 0.5, ytop - 0.32), sc.max() - sc.min() + 1, 0.64,
                                    boxstyle="round,pad=0,rounding_size=0.25", fc=FLAG, ec="none", zorder=2))
        ax.text((sc.min() + sc.max()) / 2, ytop, "SC", ha="center", va="center", fontfamily=NUM, fontsize=7,
                fontweight="bold", color=FLAG_INK, zorder=3)
    for s in st.itertuples():
        tyre(ax, s.start_lap if s.start_lap > 1 else 1, ytop, s.compound, s=70, z=4)
    ax.text(-0.6, ytop, "Norris", ha="right", va="center", fontsize=8, color=MUTED)
    ax.set_xlim(-0.2, T + 1)
    ax.set_ylim(len(rows) + 1.0, ytop - 0.55)
    ax.set_yticks([])
    ax.set_xticks([])
    for L in [1, 10, 20, 30, 40, 50, T]:                # lap numbers right under the strip
        ax.text(L, len(rows) - 0.25, str(L), ha="center", va="top", fontsize=7.5, color=MUTED)
    ax.text(-0.6, len(rows) - 0.25, "lap", ha="right", va="top", fontsize=7.5, color=MUTED)
    ax.spines["bottom"].set_visible(False)
    # key
    kx = T - 10.5
    ky = len(rows) + 0.7
    for j, col in enumerate(RAMP):
        ax.add_patch(Rectangle((kx + j * 1.3, ky - 0.18), 1.3, 0.36, fc=col, ec=PAPER, lw=0.5, clip_on=False))
    ax.text(kx - 0.4, ky, "stop soon", ha="right", va="center", fontsize=6.8, color=MUTED)
    ax.text(kx + len(RAMP) * 1.3 + 0.4, ky, "later", ha="left", va="center", fontsize=6.8, color=MUTED)
    for j, c in enumerate([PACE, SL, TEAM]):
        ax.add_patch(FancyBboxPatch((1.0 + j * 1.1 - 0.45, ky - 0.3), 0.9, 0.6, boxstyle="round,pad=0,rounding_size=0.2",
                                    fc=c, ec="none", clip_on=False))
        ax.plot(1.0 + j * 1.1, ky, "o", ms=2.4, color="white", clip_on=False)
    ax.text(4.0, ky, "box this lap", ha="left", va="center", fontsize=6.8, color=MUTED)
    return save(fig, "live_qatar")


if __name__ == "__main__":
    for fn in (harness_fig, window, compare, sc_timing, live_qatar):
        print(fn())

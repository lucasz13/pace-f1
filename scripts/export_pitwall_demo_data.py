"""Export real 2026 Austrian GP (Round 8, 22 cars, Laps 42-46) telemetry & PACE-F1 data
for the interactive Pit-Wall Simulator page (site/pitwall_demo/) and Slide 10 demo animation.

    python scripts/export_pitwall_demo_data.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pace_f1.analysis.incidents import TEL, race_samples
from pace_f1.data.geometry import XY_SCALE
from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT, SILVER_DIR

OUT_DIR = PROJECT_ROOT / "site" / "pitwall_demo"
YEAR, RND, HERO = 2026, 8, "ANT"

TEAM_COLORS = {
    "Mercedes": "#27F4D2",
    "Red Bull Racing": "#3671C6",
    "McLaren": "#FF8000",
    "Ferrari": "#E8002D",
    "Racing Bulls": "#6692FF",
    "Audi": "#F50537",
    "Alpine": "#FF87BC",
    "Haas F1 Team": "#B6BABD",
    "Williams": "#64C4FF",
    "Aston Martin": "#229971",
    "Cadillac": "#EAB308",
}


def main() -> None:
    S, cl = race_samples(YEAR, RND)
    L = float(cl.length)

    laps = pd.read_parquet(SILVER_DIR / "laps.parquet")
    l26 = laps[(laps.year == YEAR) & (laps["round"] == RND) & (laps.session_id == "R")].copy()
    res = pd.read_parquet(SILVER_DIR / "results.parquet")
    r26 = res[(res.year == YEAR) & (res["round"] == RND) & (res.session_id == "R")].copy()

    # Race window: ANT L42 start -> ANT L46 end (~360 s = 5 laps, centered on decision lap 44)
    ant_laps = l26[l26.driver_id == HERO].set_index("lap_number")
    t_start = float(ant_laps.at[42, "lap_start_session_s"])
    t_l44_start = float(ant_laps.at[44, "lap_start_session_s"])
    t_l44_end = float(ant_laps.at[44, "lap_end_session_s"])
    t_end = float(ant_laps.at[45, "lap_end_session_s"])  # 4 full laps (L42, L43, L44, L45 ~ 287s)

    # Pit lane polyline from RUS's real L43->L44 pit stop
    pos = pd.read_parquet(TEL / f"pos_{YEAR}_{RND:02d}.parquet")
    pos_win = pos[pos.t_s.between(t_start - 15, t_end + 15)].sort_values("t_s")

    rus_l44 = l26[(l26.driver_id == "RUS") & (l26.lap_number == 44)].iloc[0]
    rus_l43 = l26[(l26.driver_id == "RUS") & (l26.lap_number == 43)].iloc[0]
    rus_p = pos_win[pos_win.driver_id == "RUS"]
    rus_t = rus_p.t_s.to_numpy()
    rus_xy = rus_p[["x", "y"]].to_numpy(float) * XY_SCALE
    rus_in = float(rus_l43.pit_in_session_s) if pd.notna(rus_l43.pit_in_session_s) else t_l44_start - 18.0
    rus_out = float(rus_l44.pit_out_session_s) if pd.notna(rus_l44.pit_out_session_s) else t_l44_start + 15.0
    pit_mask = (rus_t >= rus_in - 6.0) & (rus_t <= rus_out + 4.0)
    pit_xy = rus_xy[pit_mask][::2]

    # Normalize track coordinates into [0, 1] bounding box preserving aspect ratio
    ring = np.vstack([cl.xy, cl.xy[:1]])
    all_pts = np.vstack([ring, pit_xy]) if len(pit_xy) else ring
    xmin, ymin = all_pts.min(axis=0)
    xmax, ymax = all_pts.max(axis=0)
    span_x, span_y = float(xmax - xmin), float(ymax - ymin)
    scale = max(span_x, span_y)

    def norm(xy_arr: np.ndarray) -> list[list[float]]:
        nx = (xy_arr[:, 0] - xmin) / scale
        ny = (xy_arr[:, 1] - ymin) / scale
        return [[round(float(a), 4), round(float(b), 4)] for a, b in zip(nx, ny)]

    # Sample track centerline cleanly (~180 points)
    step_cl = max(1, len(ring) // 180)
    track_norm = norm(ring[::step_cl])
    if track_norm[-1] != track_norm[0]:
        track_norm.append(track_norm[0])
    pit_norm = norm(pit_xy) if len(pit_xy) else []

    # Build 22-driver roster metadata + 1 Hz position/progress tracks across [t_start, t_end]
    times = np.arange(t_start, t_end + 0.01, 1.0)
    roster = []
    tracks_out = {}
    prog_all = {}

    for row in r26.sort_values("finish_position").itertuples(index=False):
        d = str(row.driver_id)
        team = str(row.team_id)
        dlaps = l26[l26.driver_id == d].sort_values("lap_number")
        max_lap_d = int(dlaps.lap_number.max()) if not dlaps.empty else 0
        retired_before = max_lap_d < 42

        # Per-lap info dictionary for laps 41..46
        lap_info = {}
        for lr in dlaps[dlaps.lap_number.between(41, 46)].itertuples(index=False):
            lap_info[int(lr.lap_number)] = {
                "pos": int(lr.position) if pd.notna(lr.position) else 20,
                "comp": str(lr.compound)[0] if pd.notna(lr.compound) else "H",
                "compound": str(lr.compound) if pd.notna(lr.compound) else "HARD",
                "age": int(lr.tyre_life) if pd.notna(lr.tyre_life) else 1,
                "lt": round(float(lr.lap_time_s), 3) if pd.notna(lr.lap_time_s) else None,
                "t_end": round(float(lr.lap_end_session_s), 2) if pd.notna(lr.lap_end_session_s) else None,
                "pit_in": round(float(lr.pit_in_session_s), 2) if pd.notna(lr.pit_in_session_s) else None,
                "pit_out": round(float(lr.pit_out_session_s), 2) if pd.notna(lr.pit_out_session_s) else None,
            }

        # Total stops made up to lap 44
        stops_44 = int(dlaps[(dlaps.lap_number <= 44) & dlaps.pit_in_session_s.notna()].shape[0])

        roster.append({
            "id": d,
            "team": team,
            "color": TEAM_COLORS.get(team, "#94A3B8"),
            "retired_before": retired_before,
            "max_lap": max_lap_d,
            "stops_44": stops_44,
            "laps": lap_info,
        })

        if retired_before:
            continue

        dp = pos_win[pos_win.driver_id == d]
        if dp.empty:
            continue
        td = dp.t_s.to_numpy()
        xyd = dp[["x", "y"]].to_numpy(float) * XY_SCALE
        xs = np.interp(times, td, xyd[:, 0])
        ys = np.interp(times, td, xyd[:, 1])
        nx = np.round((xs - xmin) / scale, 4).tolist()
        ny = np.round((ys - ymin) / scale, 4).tolist()

        # Distance run for live gap & live order calculation (anchored strictly to exact timing laps)
        s_proj, _ = cl.project(np.column_stack([xs, ys]))
        step = np.diff(s_proj)
        step = np.where(step < -L / 2, step + L, np.where(step > L / 2, step - L, step))
        # Find the exact lap driver d is on at t_start using official lap_start/lap_end timestamps
        dl_valid = dlaps[dlaps.lap_start_session_s.notna() & dlaps.lap_end_session_s.notna()]
        on_lap = dl_valid[(dl_valid.lap_start_session_s <= t_start + 0.05) & (dl_valid.lap_end_session_s > t_start + 0.05)]
        if not on_lap.empty:
            lr0 = on_lap.iloc[0]
            lap0 = int(lr0.lap_number)
            # Handle start/finish wraparound if GPS projection is slightly before/after s=0
            frac_time = (t_start - float(lr0.lap_start_session_s)) / max(1.0, float(lr0.lap_end_session_s - lr0.lap_start_session_s))
            if frac_time < 0.25 and s_proj[0] > 0.75 * L:
                s0 = s_proj[0] - L
            elif frac_time > 0.75 and s_proj[0] < 0.25 * L:
                s0 = s_proj[0] + L
            else:
                s0 = s_proj[0]
        else:
            lap0 = int(dlaps.lap_number.max()) if not dlaps.empty else 42
            s0 = s_proj[0]
        dist = (lap0 - 1) * L + s0 + np.r_[0.0, np.cumsum(step)]
        prog_all[d] = dist
        tracks_out[d] = {
            "x": nx,
            "y": ny,
            "d": [round(float(v), 1) for v in dist],
        }

    # Load real PACE-F1 live planner & multi-agent audit card
    ant_live = json.loads((ARTIFACT_DIR / "review" / "2026_top10" / "map_8_ANT_live.json").read_text(encoding="utf-8"))
    ant_card = json.loads((ARTIFACT_DIR / "agents" / "master" / "2026" / "2026_8_ANT_44.json").read_text(encoding="utf-8"))

    payload = {
        "meta": {
            "year": YEAR,
            "round": RND,
            "event": "Austrian Grand Prix",
            "circuit": "Red Bull Ring",
            "total_laps": 71,
            "hero": HERO,
            "hero_name": "Kimi Antonelli",
            "hero_team": "Mercedes",
            "decision_lap": 44,
            "track_length_m": round(L, 1),
            "t_start": round(t_start, 2),
            "t_l44_start": round(t_l44_start, 2),
            "t_l44_end": round(t_l44_end, 2),
            "t_end": round(t_end, 2),
            "n_frames": len(times),
            "aspect": round(span_x / span_y, 3),
            "aspect_norm": [round(span_x / scale, 4), round(span_y / scale, 4)],
            "pit_loss_s": 21.2,
            "sc_rate_rel": 0.78,
            "hard_cap_laps": 27,
            "ant_deg_s_per_lap": 1.39,
            "remaining_sets": {"HARD": 1, "MEDIUM": 0, "SOFT": 0},
        },
        "track": track_norm,
        "pit": pit_norm,
        "roster": roster,
        "tracks": tracks_out,
        "live_planner": {str(x["lap"]): x for x in ant_live["laps"] if x["lap"] in (42, 43, 44, 49, 50, 51)},
        "audit": {
            "grade": ant_card["master"]["card"]["grade"],
            "headline": ant_card["master"]["card"]["headline"],
            "alternatives": ant_card["master"]["card"]["alternatives"],
            "expert_note": ant_card["master"]["card"]["expert_note"],
            "pass1_decision": ant_card["earlier"][0]["checker"]["check"]["decision"],
            "pass1_issue": ant_card["earlier"][0]["checker"]["check"]["issues"][0]["problem"],
            "pass2_decision": ant_card["checker"]["check"]["decision"],
            "sha256_prefix": "8cff6f71efbb",
            "master_model": "Claude Opus 5.5",
            "checker_model": "Claude Sonnet 5.5",
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "austria_2026_pitwall_data.json"
    js_path = OUT_DIR / "austria_2026_pitwall_data.js"
    raw = json.dumps(payload, separators=(",", ":"))
    json_path.write_text(raw, encoding="utf-8")
    js_path.write_text(f"window.PITWALL_DATA = {raw};\n", encoding="utf-8")
    print(f"Exported {len(roster)} drivers ({len(tracks_out)} live on track), {len(times)} frames -> {js_path} ({len(raw)/1024:.1f} KB)")


if __name__ == "__main__":
    main()

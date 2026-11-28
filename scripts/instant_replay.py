"""Replay the instant incident call on real races (D-119). Local, no AI.

    python scripts/instant_replay.py detect          # alerts on the seven ten-call races, against real flags
    python scripts/instant_replay.py madrid          # second-by-second call for the field when Stroll stops

Writes artifacts/review/2026_top10/instant_detect.json and instant_madrid.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")

import numpy as np
import pandas as pd

from pace_f1.settings import ARTIFACT_DIR, SILVER_DIR

OUT = ARTIFACT_DIR / "review" / "2026_top10"
ROUNDS = (1, 4, 8, 11, 13, 14, 17)
CARS = ("NOR", "ANT", "VER", "LEC")


def detect() -> None:
    from pace_f1.analysis.incidents import FLAG, flags_after, race_samples, track_status
    from pace_f1.review.instant import alerts

    rows = []
    for r in ROUNDS:
        S, _ = race_samples(2026, r)
        st = track_status(2026, r)
        a = alerts(S, 2026, r)
        flags = st[st.status.isin(FLAG)]
        starts = flags[flags.status.shift(1) != flags.status].t_s.to_numpy()
        hits = 0
        for x in a.itertuples():
            ft, fk = flags_after(st, x.alert_s)
            esc = ft is not None and ft - x.alert_s <= 180
            hits += bool(esc)
            rows.append({"round": r, "driver": x.driver_id, "lap": x.lap, "onset_s": x.onset_s, "alert_s": x.alert_s,
                         "stopped": bool(np.isfinite(x.stopped_s)), "flag_within_180s": bool(esc),
                         "flag": fk if esc else None, "flag_after_alert_s": round(ft - x.alert_s, 1) if esc else None})
        leads = []
        for f in starts:
            before = a[(a.alert_s < f) & (a.alert_s >= f - 180)]
            leads.append(round(float(f - before.alert_s.min()), 1) if len(before) else None)
        print(f"R{r}: {len(a)} alerts, {hits} followed by a SC/VSC/red within 180 s; {len(starts)} flags, "
              f"seconds of warning before each: {leads}", flush=True)
    (OUT / "instant_detect.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    d = pd.DataFrame(rows)
    print(f"TOTAL {len(d)} alerts, {int(d.flag_within_180s.sum())} followed by a flag")
    print(d[~d.flag_within_180s].groupby("round").size().to_dict())


def madrid() -> None:
    from pace_f1.analysis.incidents import race_samples
    from pace_f1.review.instant import alerts, precompute, replay
    from pace_f1.review.oracle import race_context
    from pace_f1.review.policy import load_policy

    S, cl = race_samples(2026, 14)
    a = alerts(S, 2026, 14)
    x = a[(a.driver_id == "STR") & a.onset_s.between(4780, 4900)].iloc[0]
    ctx = race_context(2026, 14, load_policy(2026))
    print("alert", x.to_dict(), flush=True)
    tables, t0 = {}, time.time()
    for d in CARS:
        lap = int(S[(S.driver_id == d) & (S.t_s <= x.alert_s)].lap.iloc[-1])
        t = precompute(ctx, d, lap)
        if t is not None:
            tables[d] = t
            print(f"table {d} L{lap}: {len(t.labels)} options, {t.seconds}s", flush=True)
    r = replay(S, cl, x, tables, 2026, 14, ctx.race.total_laps, S.attrs["pit_entry_s_m"], until_s=4890.0)
    r.to_json(OUT / "instant_madrid.json", orient="records", indent=1)
    print(f"tables {time.time() - t0:.0f}s; decide median {r.decide_ms.median():.1f} ms, max {r.decide_ms.max():.1f} ms")
    summary = {"onset_s": float(x.onset_s), "alert_s": float(x.alert_s), "decide_ms_median": float(r.decide_ms.median()),
               "decide_ms_max": float(r.decide_ms.max()), "table_seconds": {d: t.seconds for d, t in tables.items()}, "cars": {}}
    for d, g in r.groupby("driver"):
        firm = g[g.call.isin(["BOX", "STAY"])].head(1)
        summary["cars"][d] = {"last_chance_s": float(g.since_onset_s.max()),
                              "first_firm": firm.iloc[0].to_dict() if len(firm) else None, "final": g.iloc[-1].to_dict()}
        text = "no firm call"
        if len(firm):
            f = firm.iloc[0]
            text = f"first firm {f.call} at +{f.since_onset_s:.1f} s, p={f.p_flag:.2f}, {f.m_to_commit:.0f} m to commit, gain {f.gain} (se {f.se})"
        print(d, f"last chance +{g.since_onset_s.max():.1f} s |", text, "| final:", g.call.iat[-1], g.option.iat[-1], "gain", g.gain.iat[-1])
    n = r[r.driver == "NOR"]
    print(n.iloc[::4][["since_onset_s", "p_flag", "m_to_commit", "call", "gain", "se"]].to_string())
    summary["real_vsc"] = real_vsc_value(ctx)
    (OUT / "instant_madrid_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")


def real_vsc_value(ctx) -> dict:
    """What boxing Norris on lap 14 was worth: real VSC times, every rival on its real plan, no automatic flag stop."""
    import dataclasses

    from pace_f1.analysis.incidents import track_status
    from pace_f1.review import oracle as O
    from pace_f1.review.behaviour_vec import rollout
    from pace_f1.review.branches import allocate_stop_ages
    from pace_f1.review.neutral import FlagSpec, race_events
    from pace_f1.review.realstate import race_start_s
    from pace_f1.sim.state import Strategy

    E = race_events(2026, 14)
    e = E[E.event_idx == E.event_idx.iloc[0]]
    clock, on = race_start_s(2026, 14), float(e.event_start_s.iat[0])
    st = track_status(2026, 14)
    off = float(st[(st.t_s > on) & (st.status == "7")].t_s.iat[0])
    flag = FlagSpec("VSC", on - clock, 0.0, int(e.event_idx.iat[0]), True, ())
    dw = O.decision_world(ctx, 14, flag)
    idx = ctx.ids.index("NOR")
    N, rows = 256, []
    ws = O.world_set(dw.models["snapshot"], N, "2026_14_NOR_14_real_vsc", flag, 2026)
    ws = dataclasses.replace(ws, flag_arrays=(np.full(N, on - clock), np.full(N, off - clock), np.ones(N, dtype=bool)))
    big = O._tile_ws(ws, 2)
    for m in dw.models:
        race = O._focal_inventory(dw, dw.models[m], "NOR")
        car = next(c for c in race.cars if c.driver_id == "NOR")
        real = allocate_stop_ages(car, O.focal_real(ctx, "NOR", 14), 14)
        alt = allocate_stop_ages(car, Strategy(stops=tuple((14 if s == 15 else s, c) for s, c in real.stops)), 14)
        plans = [{**ctx.real, "NOR": real}] * N + [{**ctx.real, "NOR": alt}] * N
        res, _ = rollout(race, plans, O.start_state(dw, big), big.scen, ctx.policy, ctx.event_name, set(), big.noise,
                         dw.history, rival_rule=None, forced=None)
        a, b = res.finish_position[:N], res.finish_position[N:]
        pa, pb = O.values(a, [idx])[0], O.values(b, [idx])[0]
        rows.append({"model": m, "real_points": float(pa.mean()), "box_points": float(pb.mean()),
                     "gain": float((pb - pa).mean()), "se": float((pb - pa).std(ddof=1) / np.sqrt(N)),
                     "real_win": float((a[:, idx] == 1).mean()), "box_win": float((b[:, idx] == 1).mean())})
        q = rows[-1]
        print(f"{m:16s} real {q['real_points']:.1f} pts, box L14 {q['box_points']:.1f} pts, gain {q['gain']:+.2f} "
              f"(se {q['se']:.2f}), wins {q['real_win']:.0%} -> {q['box_win']:.0%}", flush=True)
    g = np.array([r["gain"] for r in rows])
    print(f"real-VSC value over {len(rows)} versions: mean {g.mean():+.2f}, range {g.min():+.2f} to {g.max():+.2f}")
    return {"vsc_on": on, "vsc_ending": off, "versions": rows, "mean_gain": float(g.mean()),
            "min_gain": float(g.min()), "max_gain": float(g.max())}


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    {"detect": detect, "madrid": madrid}[sys.argv[1]]()

"""Pit-commit geometry per circuit-season, and `time_to_commit` per event-car.

Completes Aim A1 (v2 plan §2.3): for every race with position data, recover the
circuit centreline, locate the pit entry from where pitting cars leave the racing
line, and derive the commit point. Then, for every (neutralisation, car) row in
the event table, compute how many seconds that car had before it next reached the
commit point.

Two outputs:

* `data/silver/circuit_geometry.parquet` — one row per race: lap length, entry
  and commit points with the divergence spread that is their uncertainty, and the
  number of pitting cars the estimate rests on. G1 requires the margin
  uncertainty to be reported, not assumed away.
* `time_to_commit_s` and its companions joined onto
  `data/silver/neutralisation_events.parquet`.

    python scripts/build_commit_geometry.py [--workers 10]
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pace_f1.settings import DATA_DIR, SILVER_DIR

_W: dict = {}
LAP_COLS = ["year", "round", "session_id", "driver_id", "driver_number", "lap_number",
            "pit_in_session_s", "pit_out_session_s", "lap_start_session_s", "lap_end_session_s"]


def _init():
    import fastf1
    fastf1.Cache.enable_cache(str(DATA_DIR / "raw" / "fastf1_cache"))
    laps = pd.read_parquet(SILVER_DIR / "laps.parquet", columns=LAP_COLS)
    _W["laps"] = laps[laps.session_id == "R"]
    _W["events"] = pd.read_parquet(SILVER_DIR / "neutralisation_events.parquet")
    sess = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    _W["names"] = {(int(r.year), int(r._3 if hasattr(r, "_3") else r.round)): str(r.event_name)
                   for r in sess[sess.session_id == "R"].itertuples()}


def _race(key):
    import fastf1

    from pace_f1.data.geometry import circuit_geometry, time_to_commit

    y, rd = key
    name = _W["names"].get((y, rd))
    L = _W["laps"]
    L = L[(L.year == y) & (L["round"] == rd)]
    if name is None or L.empty:
        return None, []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = fastf1.get_session(y, name, "R")
            s.load(laps=False, telemetry=True, weather=False, messages=False)
        pos = s.pos_data
    except Exception as e:
        return {"year": y, "round": rd, "error": f"{type(e).__name__}: {str(e)[:80]}"}, []
    if not pos:
        return {"year": y, "round": rd, "error": "no position data"}, []

    geo = circuit_geometry(pos, L)
    if geo is None:
        return {"year": y, "round": rd, "error": "geometry failed"}, []
    cl = geo.pop("centreline")
    geo.update({"year": y, "round": rd,
                "cars_with_position": len(pos),
                "cars_in_laps": int(L.driver_number.nunique())})

    num_of = dict(L[["driver_id", "driver_number"]].dropna().drop_duplicates().values)
    ev = _W["events"]
    ev = ev[(ev.year == y) & (ev["round"] == rd)]
    rows = []
    for r in ev.itertuples():
        dn = str(num_of.get(r.driver_id, ""))
        if dn not in pos:
            continue
        tc = time_to_commit(pos[dn], cl, geo["commit_s_m"], float(r.event_start_s))
        rows.append({"year": y, "round": rd, "event_idx": int(r.event_idx),
                     "driver_id": r.driver_id, **tc})
    return geo, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    ev = pd.read_parquet(SILVER_DIR / "neutralisation_events.parquet")
    keys = sorted({(int(y), int(r)) for y, r in ev[["year", "round"]].drop_duplicates().values})
    print(f"races with neutralisation events: {len(keys)}", flush=True)

    t0 = time.time()
    geos, tcs = [], []
    with get_context("fork").Pool(args.workers, initializer=_init) as pool:
        for i, (g, rows) in enumerate(pool.imap_unordered(_race, keys), 1):
            if g is not None:
                geos.append(g)
            tcs += rows
            if i % 10 == 0 or i == len(keys):
                print(f"  {i}/{len(keys)} races, {len(tcs)} car-rows, {time.time()-t0:.0f}s", flush=True)

    G = pd.DataFrame(geos)
    G.to_parquet(SILVER_DIR / "circuit_geometry.parquet", index=False)
    T = pd.DataFrame(tcs)
    # idempotent: a re-run must replace the previous columns, not merge beside them.
    # Without this a second run produces time_to_commit_s_x / _y and the table
    # silently stops having the column the rest of the pipeline reads.
    produced = [c for c in T.columns if c not in ("year", "round", "event_idx", "driver_id")]
    ev = ev.drop(columns=[c for c in ev.columns if c in produced
                          or any(c == f"{p_}_{suf}" for p_ in produced for suf in ("x", "y"))],
                 errors="ignore")
    out = ev.merge(T, on=["year", "round", "event_idx", "driver_id"], how="left")
    out.to_parquet(SILVER_DIR / "neutralisation_events.parquet", index=False)

    ok = G[G.get("error").isna()] if "error" in G.columns else G
    print("\nGEOMETRY")
    print(f"  races solved {len(ok)} / {len(G)}")
    if len(ok):
        print(f"  lap length m      median {ok.lap_length_m.median():.0f}")
        print(f"  entry, frac of lap median {ok.entry_s_frac.median():.3f} "
              f"(IQR {ok.entry_s_frac.quantile(.25):.3f}-{ok.entry_s_frac.quantile(.75):.3f})")
        print(f"  divergence IQR m  median {ok.spread_iqr_m.median():.1f}  p90 {ok.spread_iqr_m.quantile(.9):.1f}")
        print(f"  pitting cars used median {ok.n.median():.0f}")
    print("\nTIME TO COMMIT")
    print(f"  rows with a value {out.time_to_commit_s.notna().sum()} / {len(out)} "
          f"({out.time_to_commit_s.notna().mean():.3f})")
    v = out.time_to_commit_s.dropna()
    if len(v):
        print(f"  seconds: median {v.median():.1f}  IQR {v.quantile(.25):.1f}-{v.quantile(.75):.1f}  p90 {v.quantile(.9):.1f}")
    print("DONE")


if __name__ == "__main__":
    main()

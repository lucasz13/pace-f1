"""Incident table from telemetry: one row per (incident, review delay) (D-78).

    python scripts/build_incidents.py [--years 2018-2026] [--workers 2]

For each race with telemetry, detect slow/stopped cars (`analysis.incidents`)
and describe each at onset + Δ for Δ in DELAYS, using samples up to that instant
only. Rows where a SC/VSC/red is already out at the instant are dropped (the
question is whether one is coming). Outcome columns: the next SC/VSC/red after
the instant (seconds, kind) and the first yellow after the onset.

Alongside, every car's place at each (incident, delay) instant (`field_at`): lap,
metres to the pit entry, in the pit lane. It tells which cars could still box
on the lap of the incident, which is what makes an incident a decision point.

Per race: data/silver/incidents/inc_<year>_<rr>.parquet and field_<year>_<rr>.parquet
(resumable); then all races concatenated into data/silver/incidents.parquet and
incidents_field.parquet.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from multiprocessing import get_context

import pandas as pd

from pace_f1.settings import SILVER_DIR

OUT = SILVER_DIR / "incidents"
DELAYS = (2.0, 5.0, 10.0, 20.0, 40.0)


def _one(key):
    year, rnd = key
    warnings.simplefilter("ignore")
    import numpy as np
    from pace_f1.analysis.incidents import (FLAG, detect, features_at, field_at, flags_after,
                                            race_samples, status_at, track_status)
    f = OUT / f"inc_{year}_{rnd:02d}.parquet"
    try:
        r = race_samples(year, rnd)
    except Exception as exc:          # noqa: BLE001
        return f"{year} R{rnd}: error {type(exc).__name__}: {exc}"
    if r is None:
        return f"{year} R{rnd}: no telemetry or centreline"
    S, cl = r
    sess = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    total = int(sess[(sess.year == year) & (sess["round"] == rnd) & (sess.session_id == "R")].total_laps.iat[0])
    st = track_status(year, rnd)
    inc = detect(S)
    rows, field = [], []
    for i, x in enumerate(inc.itertuples(index=False)):
        xs = pd.Series(x._asdict())
        ys = st[(st.t_s >= x.onset_s - 30) & (st.status == "2")].t_s
        first_yellow = float(ys.min()) if len(ys) else np.nan
        for dl in DELAYS:
            t = x.onset_s + dl
            if status_at(st, np.array([t]))[0] in FLAG:
                continue
            row = features_at(S, xs, t, cl, S.attrs["pit_entry_s_m"], total)
            ft, fk = flags_after(st, t)
            row.update(year=year, round=rnd, incident=i, delay_s=dl,
                       next_flag_s=np.nan if ft is None else ft - t, next_flag=fk,
                       yellow_after_onset_s=first_yellow - x.onset_s)
            rows.append(row)
            field.append(field_at(S, t, cl, S.attrs["pit_entry_s_m"]).assign(
                year=year, round=rnd, incident=i, delay_s=dl))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (pd.concat(field, ignore_index=True) if field else pd.DataFrame()).to_parquet(
        OUT / f"field_{year}_{rnd:02d}.parquet", index=False)
    df.to_parquet(f, index=False)
    return f"{year} R{rnd}: {len(inc)} incidents"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2018-2026")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    y0, y1 = (int(v) for v in a.years.split("-")) if "-" in a.years else (int(a.years),) * 2
    tel = SILVER_DIR / "telemetry"
    races = sorted({(int(p.stem.split("_")[1]), int(p.stem.split("_")[2])) for p in tel.glob("car_*.parquet")})
    races = [k for k in races if y0 <= k[0] <= y1]
    if not a.redo:
        races = [k for k in races if not ((OUT / f"inc_{k[0]}_{k[1]:02d}.parquet").exists()
                                          and (OUT / f"field_{k[0]}_{k[1]:02d}.parquet").exists())]
    print(f"{len(races)} races to process", flush=True)
    if races:
        with get_context("spawn").Pool(a.workers) as pool:
            for msg in pool.imap_unordered(_one, races):
                print(msg, flush=True)
    fields = [p for p in (pd.read_parquet(q) for q in sorted(OUT.glob("field_*.parquet"))) if len(p)]
    if fields:
        pd.concat(fields, ignore_index=True).to_parquet(SILVER_DIR / "incidents_field.parquet", index=False)
    parts = [pd.read_parquet(p) for p in sorted(OUT.glob("inc_*.parquet"))]
    parts = [p for p in parts if len(p)]
    if parts:
        allinc = pd.concat(parts, ignore_index=True)
        allinc.to_parquet(SILVER_DIR / "incidents.parquet", index=False)
        print(f"incidents.parquet: {allinc.groupby(['year', 'round', 'incident']).ngroups} incidents, "
              f"{len(allinc)} rows", flush=True)


if __name__ == "__main__":
    sys.exit(main())

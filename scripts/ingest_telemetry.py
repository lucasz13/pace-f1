"""Car telemetry for every race, for incident precursors (slow or stopped cars).

    python scripts/ingest_telemetry.py [--years 2018-2026] [--rounds 5,7]

Per race, from FastF1 (cache in data/raw/fastf1_cache, the raw zone):
* data/silver/telemetry/car_<year>_<rr>.parquet: driver_id, t_s (session
  seconds, as the other streams), speed (km/h), gear, throttle, brake;
* data/silver/telemetry/pos_<year>_<rr>.parquet: driver_id, t_s, x, y, z, on_track.

Resumable: races with both files are skipped. Sealed races (2026 R12+) are left
alone until unsealing. Errors are logged to data/manifests/telemetry_log.jsonl
and the run continues. FastF1's API budget is 500 calls/h; on the limit it waits.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from pace_f1.settings import MANIFEST_DIR, SILVER_DIR

OUT = SILVER_DIR / "telemetry"
LOG = MANIFEST_DIR / "telemetry_log.jsonl"
from pace_f1.data.sealed import SEALED_FROM  # noqa: E402  (2026, 18) since D-117


def _secs(td: pd.Series) -> np.ndarray:
    return td.dt.total_seconds().to_numpy(dtype="float64")


def one_race(year: int, rnd: int) -> dict:
    import fastf1
    s = fastf1.get_session(year, rnd, "R")
    s.load(laps=True, telemetry=True, weather=False, messages=False)
    car, pos = [], []
    for num in s.drivers:
        abbr = s.get_driver(num)["Abbreviation"]
        if num in s.car_data:
            c = s.car_data[num]
            car.append(pd.DataFrame({
                "driver_id": abbr, "t_s": _secs(c["SessionTime"]),
                "speed": c["Speed"].astype("float32"), "gear": c["nGear"].astype("int8"),
                "throttle": c["Throttle"].astype("float32"), "brake": c["Brake"].astype(bool)}))
        if num in s.pos_data:
            p = s.pos_data[num]
            pos.append(pd.DataFrame({
                "driver_id": abbr, "t_s": _secs(p["SessionTime"]),
                "x": p["X"].astype("float32"), "y": p["Y"].astype("float32"),
                "z": p["Z"].astype("float32"), "on_track": (p["Status"] == "OnTrack")}))
    if not car or not pos:
        raise ValueError("no telemetry in session")
    car, pos = pd.concat(car, ignore_index=True), pd.concat(pos, ignore_index=True)
    car.to_parquet(OUT / f"car_{year}_{rnd:02d}.parquet", index=False)
    pos.to_parquet(OUT / f"pos_{year}_{rnd:02d}.parquet", index=False)
    return {"drivers": int(car.driver_id.nunique()), "car_rows": len(car), "pos_rows": len(pos)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2018-2026")
    ap.add_argument("--rounds", default=None)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    import logging
    logging.getLogger("fastf1").setLevel(logging.WARNING)
    from fastf1.exceptions import RateLimitExceededError
    from pace_f1.data.fastf1_client import enable_cache
    enable_cache()
    y0, y1 = (int(x) for x in a.years.split("-")) if "-" in a.years else (int(a.years),) * 2
    sess = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    races = sess[(sess.session_id == "R") & sess.year.between(y0, y1)][["year", "round"]]
    races = sorted((int(y), int(r)) for y, r in races.itertuples(index=False) if (y, r) < SEALED_FROM)
    if a.rounds:
        keep = {int(x) for x in a.rounds.split(",")}
        races = [x for x in races if x[1] in keep]
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [(y, r) for y, r in races
            if not ((OUT / f"car_{y}_{r:02d}.parquet").exists() and (OUT / f"pos_{y}_{r:02d}.parquet").exists())]
    print(f"{len(races)} races, {len(todo)} to fetch", flush=True)
    for i, (y, r) in enumerate(todo):
        t = time.time()
        while True:
            rec = {"year": y, "round": r, "ts": datetime.now(UTC).isoformat()}
            try:
                rec.update(status="ok", **one_race(y, r))
            except RateLimitExceededError as exc:
                print(f"  rate limit at {y} R{r}: waiting 15 min ({exc})", flush=True)
                time.sleep(900)
                continue
            except Exception as exc:          # noqa: BLE001 - recorded, not fatal
                rec.update(status="error", error=f"{type(exc).__name__}: {exc}")
            break
        rec["duration_s"] = round(time.time() - t, 1)
        with open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{i + 1}/{len(todo)}] {y} R{r}: {rec['status']} {rec.get('error', '')} {rec['duration_s']}s",
              flush=True)


if __name__ == "__main__":
    sys.exit(main())

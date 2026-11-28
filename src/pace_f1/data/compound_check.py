"""Tyre compounds checked against OpenF1, stint by stint (D-89).

FastF1 and OpenF1 both read the official timing feed, but they can disagree on
a whole stint: 2024 Spa has Alonso and Stroll on MEDIUM for 31 laps where both
OpenF1 and Aston Martin's debrief say HARD; 2025 Melbourne has Bearman on
INTERMEDIATE where OpenF1 says MEDIUM and Haas's race recap agrees with FastF1.
Neither source wins by default, so every silver stint from 2023 on gets a status:

* agree          - OpenF1 matches on the stint's interior laps;
* boundary       - a stint of 1-2 laps that differs (pit-lap bookkeeping);
* filled         - FastF1 has no compound, OpenF1 one value: filled from OpenF1;
* conflict       - the interior laps mostly disagree: compound kept, unknown;
* wet_kept       - such a disagreement where FastF1 records a wet-weather tyre:
                   OpenF1 back-fills wet opening stints with the next slick (2025
                   Melbourne, Spa and Miami sprint, 2023 Spa sprint all started
                   on wet-weather tyres, as FastF1 has it), so FastF1 is kept;
* override       - a sourced correction in data/compound_overrides.json;
* unchecked      - no OpenF1 data for the stint.

laps.parquet keeps the FastF1 value in `compound_fastf1`; the repair is
idempotent. A review abstains where the compound it needs is a conflict.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd

from pace_f1.settings import MANIFEST_DIR, PROJECT_ROOT, SILVER_DIR

FIRST_YEAR = 2023                                  # OpenF1 coverage starts here
OVERRIDES = PROJECT_ROOT / "data" / "compound_overrides.json"
CHECK_FILE = MANIFEST_DIR / "compound_check.parquet"
OPENF1_NAME = {"FP1": "Practice 1", "FP2": "Practice 2", "FP3": "Practice 3", "Q": "Qualifying",
               "SQ": "Sprint Qualifying", "SS": "Sprint Qualifying", "S": "Sprint", "R": "Race"}
MATCH_TOLERANCE_H = 6.0
MISSING = {"", "None", "nan", "TEST_UNKNOWN", "UNKNOWN"}
WET = ("INTERMEDIATE", "WET")


def _norm(c) -> str | None:
    return None if c is None or (isinstance(c, float) and pd.isna(c)) or str(c) in MISSING else str(c).upper()


def openf1_lap_compounds(stints: Iterable[dict]) -> dict[tuple[int, int], str]:
    """(driver_number, lap) -> compound from an OpenF1 /stints payload."""
    out: dict[tuple[int, int], str] = {}
    for s in stints:
        c = _norm(s.get("compound"))
        if c is None or s.get("lap_start") is None or s.get("lap_end") is None:
            continue
        for lap in range(int(s["lap_start"]), int(s["lap_end"]) + 1):
            out[(int(s["driver_number"]), lap)] = c
    return out


def check_session(laps: pd.DataFrame, of1: dict[tuple[int, int], str]) -> pd.DataFrame:
    """One row per silver stint of one session: FastF1 vs OpenF1 compound."""
    rows = []
    for (drv, num, stint), g in laps.groupby(["driver_id", "driver_number", "stint_id"], dropna=False):
        g = g.sort_values("lap_number")
        mine = [_norm(c) for c in g.compound_fastf1]
        ff1 = next((c for c in mine if c is not None), None)
        laps_ = [int(x) for x in g.lap_number]
        inner = laps_[1:-1] if len(laps_) >= 3 else laps_
        theirs = [of1.get((int(num), lap)) for lap in inner] if pd.notna(num) else []
        theirs = [c for c in theirs if c is not None]
        if not theirs:
            status, value = "unchecked", ff1
        elif ff1 is None:
            status, value = ("filled", theirs[0]) if len(set(theirs)) == 1 else ("unchecked", None)
        elif sum(c != ff1 for c in theirs) == 0:
            status, value = "agree", ff1
        elif len(laps_) < 3:
            status, value = "boundary", ff1
        elif sum(c != ff1 for c in theirs) * 2 > len(theirs):
            status, value = ("wet_kept" if ff1 in WET else "conflict"), ff1
        else:
            status, value = "agree", ff1
        other = pd.Series(theirs).mode().iat[0] if theirs else None
        rows.append({"driver_id": drv, "stint_id": stint, "first_lap": laps_[0], "last_lap": laps_[-1],
                     "fastf1": ff1, "openf1": other, "status": status, "compound": value, "source": None})
    return pd.DataFrame(rows)


def load_overrides() -> list[dict]:
    if not OVERRIDES.exists():
        return []
    doc = json.loads(OVERRIDES.read_text(encoding="utf-8"))
    if doc.get("schema") != "pace_compound_overrides/1":
        raise ValueError(f"invalid compound overrides: {OVERRIDES}")
    return doc["overrides"]


def apply_overrides(checks: pd.DataFrame, overrides: list[dict]) -> pd.DataFrame:
    """Sourced corrections win over both feeds; each must cover exactly one silver stint."""
    checks = checks.copy()
    for o in overrides:
        m = ((checks.year == o["year"]) & (checks["round"] == o["round"]) & (checks.session_id == o["session_id"])
             & (checks.driver_id == o["driver_id"]) & (checks.first_lap == o["laps"][0])
             & (checks.last_lap == o["laps"][1]))
        if m.sum() != 1:
            raise ValueError(f"compound override matches {int(m.sum())} stints: {o}")
        checks.loc[m, ["status", "compound", "source"]] = ["override", o["compound"], o["source"]]
    return checks


def _match_sessions(silver: pd.DataFrame, client) -> list[tuple[pd.Series, dict]]:
    out = []
    for year, grp in silver.groupby("year"):
        cands = client.fetch("sessions", {"year": int(year)})
        cands = cands if isinstance(cands, list) else []
        for _, row in grp.iterrows():
            want = OPENF1_NAME.get(row.session_id)
            target = pd.Timestamp(row.date_utc).to_pydatetime().replace(tzinfo=None)
            best, best_h = None, MATCH_TOLERANCE_H
            for c in cands:
                if c.get("session_name") != want or c.get("is_cancelled"):
                    continue
                h = abs((datetime.fromisoformat(c["date_start"]).replace(tzinfo=None) - target).total_seconds()) / 3600
                if h <= best_h:
                    best, best_h = c, h
            if best is not None:
                out.append((row, best))
    return out


def repair_silver_laps(years: Iterable[int] | None = None, client=None, log=print) -> pd.DataFrame:
    """Check every silver stint from 2023 against OpenF1 and rewrite laps.parquet."""
    from pace_f1.data.openf1_client import OpenF1Client, OpenF1Error

    path = SILVER_DIR / "laps.parquet"
    laps = pd.read_parquet(path)
    if "compound_fastf1" not in laps:
        laps["compound_fastf1"] = laps["compound"]
    years = sorted(set(years or laps.year[laps.year >= FIRST_YEAR].unique()))
    sessions = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    sessions = sessions[sessions.year.isin(years)]
    own = client is None
    client = client or OpenF1Client(cache_dir=PROJECT_ROOT / "data" / "raw" / "openf1")
    frames = []
    try:
        matched = _match_sessions(sessions, client)
        log(f"compound check: {len(matched)}/{len(sessions)} sessions matched to OpenF1")
        for row, s in matched:
            try:
                payload = client.fetch("stints", {"session_key": s["session_key"]})
            except OpenF1Error as exc:     # the session's stints stay unchecked
                log(f"  {row.year} R{row['round']} {row.session_id}: {exc}")
                payload = []
            of1 = openf1_lap_compounds(payload if isinstance(payload, list) else [])
            sl = laps[(laps.year == row.year) & (laps["round"] == row["round"]) & (laps.session_id == row.session_id)]
            c = check_session(sl, of1)
            if len(c):
                frames.append(c.assign(year=row.year, round=row["round"], session_id=row.session_id))
    finally:
        if own:
            client.close()
    checks = apply_overrides(pd.concat(frames, ignore_index=True), load_overrides())
    key = ["year", "round", "session_id", "driver_id", "stint_id"]
    n = len(laps)
    laps = laps.drop(columns=["compound_check"], errors="ignore").merge(
        checks[key + ["status", "compound"]].rename(columns={"status": "compound_check", "compound": "_fixed"}),
        on=key, how="left")
    laps["compound"] = laps["_fixed"].where(laps.compound_check.isin(["filled", "override"]), laps.compound_fastf1)
    laps = laps.drop(columns="_fixed")
    if len(laps) != n:
        raise RuntimeError(f"compound check changed the lap count: {n} -> {len(laps)}")
    laps.to_parquet(path, index=False)
    CHECK_FILE.parent.mkdir(parents=True, exist_ok=True)
    checks.to_parquet(CHECK_FILE, index=False)
    _check_conflicts.cache_clear()
    log("compound check: " + ", ".join(f"{k} {v}" for k, v in checks.status.value_counts().items()))
    return checks


@lru_cache(maxsize=1)
def _check_conflicts() -> frozenset:
    if not CHECK_FILE.exists():
        return frozenset()
    c = pd.read_parquet(CHECK_FILE, columns=["year", "round", "session_id", "driver_id", "status"])
    c = c[c.status == "conflict"]
    return frozenset(zip(c.year, c["round"], c.session_id, c.driver_id))


def compound_conflicts(year: int, rnd: int, drivers: Iterable[str],
                       sessions: Iterable[str] | None = None) -> list[str]:
    """Sessions in which one of `drivers` has a stint whose compound the feeds dispute."""
    want = None if sessions is None else set(sessions)
    drivers = set(drivers)
    return sorted({s for y, r, s, d in _check_conflicts()
                   if y == year and r == rnd and d in drivers and (want is None or s in want)})


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--years", nargs="*", type=int, default=None)
    a = ap.parse_args()
    checks = repair_silver_laps(a.years)
    bad = checks[checks.status.isin(["conflict", "filled", "override"])]
    print(bad.sort_values(["year", "round", "session_id", "driver_id"]).to_string(index=False))


if __name__ == "__main__":
    _main()

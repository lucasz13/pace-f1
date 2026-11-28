"""Cross-source QA audit: FastF1 silver tables vs OpenF1 (study design section 3.6).

For every Race (R) and Sprint (S) session from 2023+ present in the silver
tables, map the session to its OpenF1 session_key and compare, per driver
(matched on driver_number):

  * lap_count            - total laps recorded
  * pit_stops            - silver: count of pit_in==True laps; openf1: /pit rows
  * stint_compounds      - ordered compound sequence across stints
  * classified_position  - final classification where available

Outputs
  data/manifests/openf1_crosscheck.parquet  (tidy: one row per session x driver x check)
  data/manifests/openf1_crosscheck.md       (human summary)

Usage:  .venv/bin/python scripts/openf1_audit.py [--years 2023 2024 ...]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pace_f1.data.openf1_client import OpenF1Client, OpenF1Error  # noqa: E402

SILVER = PROJECT_ROOT / "data" / "silver"
MANIFESTS = PROJECT_ROOT / "data" / "manifests"
OUT_PARQUET = MANIFESTS / "openf1_crosscheck.parquet"
OUT_MD = MANIFESTS / "openf1_crosscheck.md"

SESSION_NAME_BY_ID = {"R": "Race", "S": "Sprint"}
MATCH_TOLERANCE_H = 6.0  # max |date_start - silver date_utc| to accept a match
UNKNOWN_COMPOUNDS = {"", "NONE", "NAN", "NULL", "UNKNOWN", "TEST_UNKNOWN", "<NA>"}
CHECKS = ("lap_count", "pit_stops", "stint_compounds", "classified_position")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def as_records(payload) -> list[dict] | None:
    """OpenF1 returns a list on success, {'detail': 'No results found.'} when
    empty/unavailable. Return None when no data is available."""
    if isinstance(payload, list):
        return payload
    return None


def norm_compound(value) -> str:
    text = str(value).strip().upper()
    return "UNKNOWN" if text in UNKNOWN_COMPOUNDS else text


def to_int_driver(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------- silver


def silver_per_driver(laps: pd.DataFrame, results: pd.DataFrame) -> dict:
    """Per-driver facts for one silver session."""
    out: dict[int, dict] = {}
    for drv, grp in laps.groupby("driver_number"):
        num = to_int_driver(drv)
        if num is None:
            continue
        grp = grp.sort_values("lap_number")
        # Compound per stint: first non-unknown value within each stint.
        seq = []
        for _, stint in grp.groupby("stint_id", sort=True):
            comps = [norm_compound(c) for c in stint["compound"]]
            known = [c for c in comps if c != "UNKNOWN"]
            seq.append(known[0] if known else "UNKNOWN")
        out[num] = {
            "lap_count": int(len(grp)),
            "pit_stops": int(grp["pit_in"].fillna(False).astype(bool).sum()),
            "stint_compounds": "|".join(seq),
        }
    for _, row in results.iterrows():
        num = to_int_driver(row["driver_number"])
        if num is None:
            continue
        pos = row.get("classified_position")
        entry = out.setdefault(num, {})
        entry["classified_position"] = None if pd.isna(pos) else str(pos).strip()
    return out


# --------------------------------------------------------------------- openf1


def openf1_per_driver(laps, stints, pits, results) -> dict:
    """Per-driver facts for one OpenF1 session. Values are None when the
    corresponding endpoint has no data at all (e.g. /pit before 2024)."""
    out: dict[int, dict] = {}

    def entry(num: int) -> dict:
        return out.setdefault(num, {})

    lap_rows = as_records(laps)
    if lap_rows is not None:
        counts = Counter(r["driver_number"] for r in lap_rows if r.get("driver_number") is not None)
        for num, n in counts.items():
            entry(int(num))["lap_count"] = int(n)

    stint_rows = as_records(stints)
    if stint_rows is not None:
        by_drv: dict[int, list] = {}
        for r in stint_rows:
            num = r.get("driver_number")
            if num is None:
                continue
            by_drv.setdefault(int(num), []).append(r)
        for num, rows in by_drv.items():
            rows.sort(key=lambda r: (r.get("stint_number") or 0))
            entry(num)["stint_compounds"] = "|".join(
                norm_compound(r.get("compound")) for r in rows
            )

    pit_rows = as_records(pits)
    if pit_rows is not None:
        counts = Counter(r["driver_number"] for r in pit_rows if r.get("driver_number") is not None)
        # Drivers with zero stops simply have no /pit rows: fill 0 later for
        # any driver known to the session (has laps or stints).
        for num in list(out):
            entry(num)["pit_stops"] = int(counts.get(num, 0))
        for num, n in counts.items():
            entry(int(num))["pit_stops"] = int(n)

    result_rows = as_records(results)
    if result_rows is not None:
        for r in result_rows:
            num = r.get("driver_number")
            if num is None:
                continue
            if r.get("dsq"):
                val = "D"
            elif r.get("dns"):
                val = "W"
            elif r.get("dnf"):
                val = "R"
            else:
                pos = r.get("position")
                val = "NC" if pos is None else str(int(pos))
            entry(int(num))["classified_position"] = val

    return out


# ------------------------------------------------------------------- matching


def match_sessions(silver_sessions: pd.DataFrame, client: OpenF1Client):
    """Map each silver (year, round, session_id) to an OpenF1 session_key.

    Matched by year + session_name (Race/Sprint) + closest date_start within
    MATCH_TOLERANCE_H hours of the silver date_utc.
    """
    matched, unmatched = [], []
    for year, year_grp in silver_sessions.groupby("year"):
        try:
            payload = client.fetch("sessions", {"year": int(year), "session_type": "Race"})
        except OpenF1Error as exc:
            log(f"[{year}] sessions fetch failed: {exc}")
            payload = None
        candidates = as_records(payload) or []
        parsed = []
        for c in candidates:
            try:
                start = datetime.fromisoformat(c["date_start"]).replace(tzinfo=None)
            except (KeyError, TypeError, ValueError):
                continue
            parsed.append((c, start))
        for _, row in year_grp.iterrows():
            want_name = SESSION_NAME_BY_ID[row["session_id"]]
            target = pd.Timestamp(row["date_utc"]).to_pydatetime()
            best, best_dt = None, None
            for cand, start in parsed:
                if cand.get("session_name") != want_name:
                    continue
                delta_h = abs((start - target).total_seconds()) / 3600.0
                if delta_h <= MATCH_TOLERANCE_H and (best_dt is None or delta_h < best_dt):
                    best, best_dt = cand, delta_h
            if best is None:
                unmatched.append(row)
            else:
                matched.append((row, best))
    return matched, unmatched


# ---------------------------------------------------------------------- audit


def compare_session(meta: pd.Series, silver_drv: dict, open_drv: dict) -> list[dict]:
    rows = []
    all_drivers = sorted(set(silver_drv) | set(open_drv))
    for num in all_drivers:
        s = silver_drv.get(num, {})
        o = open_drv.get(num, {})
        for check in CHECKS:
            f_val = s.get(check)
            o_val = o.get(check)
            if f_val is None and o_val is None:
                continue  # nothing to compare on either side
            if f_val is None or o_val is None:
                match = pd.NA  # one source has no data for this driver/check
            else:
                match = str(f_val) == str(o_val)
            rows.append(
                {
                    "year": int(meta["year"]),
                    "round": int(meta["round"]),
                    "session_id": meta["session_id"],
                    "driver_number": int(num),
                    "check": check,
                    "fastf1_value": None if f_val is None else str(f_val),
                    "openf1_value": None if o_val is None else str(o_val),
                    "match": match,
                }
            )
    return rows


def run_audit(years: list[int]) -> None:
    sessions = pd.read_parquet(SILVER / "sessions.parquet")
    laps = pd.read_parquet(SILVER / "laps.parquet")
    results = pd.read_parquet(SILVER / "results.parquet")

    target = sessions[
        sessions["year"].isin(years) & sessions["session_id"].isin(["R", "S"])
    ].sort_values(["year", "round", "session_id"])
    log(f"Auditing {len(target)} silver R/S sessions across years {years}")

    client = OpenF1Client(cache_dir=PROJECT_ROOT / "data" / "raw" / "openf1")
    matched, unmatched = match_sessions(target, client)
    log(f"Matched {len(matched)} sessions; {len(unmatched)} unmatched")

    all_rows: list[dict] = []
    failed_sessions: list[tuple] = []
    for i, (meta, of1_sess) in enumerate(matched, 1):
        key = int(of1_sess["session_key"])
        tag = f"{meta['year']} R{meta['round']:02d} {meta['session_id']}"
        try:
            of1_laps = client.fetch("laps", {"session_key": key})
            of1_stints = client.fetch("stints", {"session_key": key})
            of1_pits = client.fetch("pit", {"session_key": key})
            of1_res = client.fetch("session_result", {"session_key": key})
        except OpenF1Error as exc:
            log(f"[{i}/{len(matched)}] {tag} (key={key}) FETCH FAILED: {exc}")
            failed_sessions.append((meta, str(exc)))
            continue

        mask = (
            (laps["year"] == meta["year"])
            & (laps["round"] == meta["round"])
            & (laps["session_id"] == meta["session_id"])
        )
        rmask = (
            (results["year"] == meta["year"])
            & (results["round"] == meta["round"])
            & (results["session_id"] == meta["session_id"])
        )
        silver_drv = silver_per_driver(laps[mask], results[rmask])
        open_drv = openf1_per_driver(of1_laps, of1_stints, of1_pits, of1_res)
        rows = compare_session(meta, silver_drv, open_drv)
        all_rows.extend(rows)
        n_mismatch = sum(1 for r in rows if r["match"] is False)
        log(f"[{i}/{len(matched)}] {tag} key={key}: {len(rows)} checks, {n_mismatch} mismatches")

    client.close()
    log(f"HTTP requests: {client.n_http_requests}, cache hits: {client.n_cache_hits}")

    df = pd.DataFrame(
        all_rows,
        columns=[
            "year", "round", "session_id", "driver_number",
            "check", "fastf1_value", "openf1_value", "match",
        ],
    )
    df["match"] = df["match"].astype("boolean")
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PARQUET, index=False)
    log(f"Wrote {len(df)} rows -> {OUT_PARQUET}")

    write_report(df, unmatched, failed_sessions, years)
    log(f"Wrote report -> {OUT_MD}")


# --------------------------------------------------------------------- report


def _delta_distribution(df: pd.DataFrame, check: str) -> pd.Series:
    sub = df[(df["check"] == check) & df["fastf1_value"].notna() & df["openf1_value"].notna()]
    f = pd.to_numeric(sub["fastf1_value"], errors="coerce")
    o = pd.to_numeric(sub["openf1_value"], errors="coerce")
    return (o - f).dropna().astype(int).value_counts().sort_index()


def write_report(df: pd.DataFrame, unmatched: list, failed: list, years: list[int]) -> None:
    lines: list[str] = []
    add = lines.append
    add("# OpenF1 vs FastF1 cross-check audit")
    add("")
    add(f"Generated: {datetime.now().isoformat(timespec='seconds')}  ")
    add(f"Years audited: {', '.join(map(str, years))}  ")
    n_sessions = df.groupby(["year", "round", "session_id"]).ngroups if len(df) else 0
    add(f"Sessions compared: {n_sessions}; comparison rows: {len(df)}")
    add("")
    add("Session matching: silver (year, round, R/S) mapped to OpenF1 session_key by "
        f"year + session_name (Race/Sprint) + start time within {MATCH_TOLERANCE_H:.0f} h.")
    add("`match` is null when one source has no data for that driver/check "
        "(e.g. the OpenF1 `/pit` endpoint has no data for 2023 sessions).")
    add("")

    add("## Match rates per check")
    add("")
    add("| check | compared | match | mismatch | null (no data) | match rate |")
    add("|---|---:|---:|---:|---:|---:|")
    for check in CHECKS:
        sub = df[df["check"] == check]
        n_null = int(sub["match"].isna().sum())
        n_match = int((sub["match"] == True).sum())  # noqa: E712
        n_mis = int((sub["match"] == False).sum())  # noqa: E712
        denom = n_match + n_mis
        rate = f"{100.0 * n_match / denom:.1f}%" if denom else "n/a"
        add(f"| {check} | {len(sub)} | {n_match} | {n_mis} | {n_null} | {rate} |")
    add("")

    for check, label in (("lap_count", "Lap-count"), ("pit_stops", "Pit-stop-count")):
        dist = _delta_distribution(df, check)
        add(f"## {label} delta distribution (openf1 - fastf1)")
        add("")
        if dist.empty:
            add("No numeric comparisons available.")
        else:
            add("| delta | n drivers |")
            add("|---:|---:|")
            for delta, n in dist.items():
                add(f"| {delta:+d} | {n} |")
        add("")

    add("## Per-year match rates")
    add("")
    add("| year | check | compared (non-null) | match rate |")
    add("|---:|---|---:|---:|")
    for (year, check), sub in df.groupby(["year", "check"]):
        nn = sub[sub["match"].notna()]
        rate = f"{100.0 * (nn['match'] == True).mean():.1f}%" if len(nn) else "n/a"  # noqa: E712
        add(f"| {year} | {check} | {len(nn)} | {rate} |")
    add("")

    add("## Worst offenders (sessions by mismatch count)")
    add("")
    mism = df[df["match"] == False]  # noqa: E712
    if mism.empty:
        add("No mismatches recorded.")
    else:
        top = (
            mism.groupby(["year", "round", "session_id"])
            .size()
            .sort_values(ascending=False)
            .head(15)
        )
        add("| year | round | session | mismatches |")
        add("|---:|---:|---|---:|")
        for (year, rnd, sid), n in top.items():
            add(f"| {year} | {rnd} | {sid} | {n} |")
        add("")
        add("### Sample mismatches (up to 5 per check)")
        add("")
        add("| year | round | session | driver | check | fastf1 | openf1 |")
        add("|---:|---:|---|---:|---|---|---|")
        def esc(v) -> str:
            return str(v).replace("|", "\\|")

        for check in CHECKS:
            for _, r in mism[mism["check"] == check].head(5).iterrows():
                add(
                    f"| {r['year']} | {r['round']} | {r['session_id']} | "
                    f"{r['driver_number']} | {check} | {esc(r['fastf1_value'])} | "
                    f"{esc(r['openf1_value'])} |"
                )
    add("")

    add("## Sessions that could not be matched to an OpenF1 session_key")
    add("")
    if not unmatched and not failed:
        add("All silver R/S sessions were matched and fetched.")
    if unmatched:
        add("| year | round | session | event | silver date_utc |")
        add("|---:|---:|---|---|---|")
        for row in unmatched:
            add(
                f"| {row['year']} | {row['round']} | {row['session_id']} | "
                f"{row['event_name']} | {row['date_utc']} |"
            )
    if failed:
        add("")
        add("Matched but data fetch failed:")
        add("")
        for meta, err in failed:
            add(f"- {meta['year']} R{meta['round']} {meta['session_id']} ({meta['event_name']}): {err}")
    add("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--years", type=int, nargs="+", default=[2023, 2024, 2025, 2026],
        help="Seasons to audit (default: 2023-2026)",
    )
    args = parser.parse_args()
    run_audit(sorted(args.years))


if __name__ == "__main__":
    main()

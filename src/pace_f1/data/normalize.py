"""Bronze/silver extraction: FastF1 raw cache -> canonical lap/result/session tables.

Runs strictly offline against the immutable cache (no API calls), parallelized
across sessions. Laps keep quality-relevant fields and are never filtered here;
cleaning is a separate, flag-based step (study design §3.6).
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from pace_f1.settings import FASTF1_CACHE_DIR, MANIFEST_DIR, SILVER_DIR

DOWNLOAD_LOG = MANIFEST_DIR / "fastf1_download_log.jsonl"

_LAP_TIMEDELTA_COLS = {
    "LapTime": "lap_time_s",
    "Sector1Time": "sector_1_s",
    "Sector2Time": "sector_2_s",
    "Sector3Time": "sector_3_s",
}


def _init_worker() -> None:
    import fastf1

    fastf1.Cache.enable_cache(str(FASTF1_CACHE_DIR))
    fastf1.Cache.offline_mode(True)
    fastf1.set_log_level("CRITICAL")


def _td_seconds(series: pd.Series) -> pd.Series:
    return series.dt.total_seconds()


def extract_session(year: int, rnd: int, session_id: str) -> dict:
    """Extract laps + results for one cached session. Runs in a worker process."""
    import fastf1

    meta = {"year": year, "round": rnd, "session_id": session_id}
    try:
        session = fastf1.get_session(year, rnd, session_id)
        session.load(laps=True, telemetry=False, weather=True, messages=True)
        laps = session.laps.copy()

        out = pd.DataFrame(
            {
                "driver_id": laps["Driver"],
                "driver_number": laps["DriverNumber"],
                "team_id": laps["Team"],
                "lap_number": laps["LapNumber"].astype("Int64"),
                "stint_id": laps["Stint"].astype("Int64"),
                "compound": laps["Compound"],
                "tyre_life": laps["TyreLife"],
                "fresh_tyre": laps["FreshTyre"],
                "position": laps["Position"].astype("Int64"),
                "track_status": laps["TrackStatus"],
                "deleted": laps["Deleted"].fillna(False).astype(bool),
                "is_accurate": laps["IsAccurate"].fillna(False).astype(bool),
                "pit_in": laps["PitInTime"].notna(),
                "pit_out": laps["PitOutTime"].notna(),
            }
        )
        for src, dst in _LAP_TIMEDELTA_COLS.items():
            out[dst] = _td_seconds(laps[src])
        # Canonical decision clock: session-relative seconds. Absolute wall clock
        # (LapStartDate) needs telemetry, which is not ingested; cross-session
        # ordering uses session dates, and OpenF1 can enrich UTC for 2023+.
        out["lap_start_session_s"] = _td_seconds(laps["LapStartTime"])
        out["lap_end_session_s"] = _td_seconds(laps["Time"])
        out["pit_in_session_s"] = _td_seconds(laps["PitInTime"])
        out["pit_out_session_s"] = _td_seconds(laps["PitOutTime"])
        for k, v in meta.items():
            out[k] = v
        out["event_name"] = str(session.event["EventName"])
        out["event_format"] = str(session.event["EventFormat"])

        weather = session.weather_data.copy()
        weather["time_session_s"] = _td_seconds(weather["Time"])
        weather = weather.drop(columns=["Time"]).rename(
            columns={
                "AirTemp": "air_temp_c",
                "TrackTemp": "track_temp_c",
                "Humidity": "humidity_pct",
                "Pressure": "pressure_mbar",
                "Rainfall": "rainfall",
                "WindSpeed": "wind_speed_ms",
                "WindDirection": "wind_direction_deg",
            }
        )
        for k, v in meta.items():
            weather[k] = v

        rcm = session.race_control_messages
        race_control = pd.DataFrame(
            {
                "time_utc": pd.to_datetime(rcm["Time"]),
                "lap": rcm.get("Lap"),
                "category": rcm["Category"],
                "flag": rcm.get("Flag"),
                "scope": rcm.get("Scope"),
                "driver_number": rcm.get("RacingNumber"),
                "message": rcm["Message"],
            }
        )
        for k, v in meta.items():
            race_control[k] = v

        res = session.results
        results = pd.DataFrame(
            {
                "driver_id": res["Abbreviation"],
                "driver_number": res["DriverNumber"],
                "team_id": res["TeamName"],
                "grid_position": res["GridPosition"],
                "finish_position": res["Position"],
                "classified_position": res["ClassifiedPosition"].astype(str),
                "status": res["Status"],
                "points": res["Points"],
            }
        )
        for k, v in meta.items():
            results[k] = v

        session_row = {
            **meta,
            "event_name": str(session.event["EventName"]),
            "event_format": str(session.event["EventFormat"]),
            "date_utc": str(session.date),
            "total_laps": getattr(session, "total_laps", None),
            "n_laps": len(out),
            "n_drivers": out["driver_id"].nunique(),
        }
        return {
            "ok": True,
            "laps": out,
            "results": results,
            "session": session_row,
            "weather": weather,
            "race_control": race_control,
        }
    except Exception as exc:  # noqa: BLE001 — record and continue; gaps are documented downstream
        return {"ok": False, **meta, "error": f"{type(exc).__name__}: {exc}"}


def _completed_sessions() -> list[tuple[int, int, str]]:
    last: dict[str, dict] = {}
    with open(DOWNLOAD_LOG) as f:
        for line in f:
            rec = json.loads(line)
            last[rec["key"]] = rec
    return [
        (r["year"], r["round"], r["session_id"])
        for r in last.values()
        if r["status"] == "ok"
    ]


def build_silver_tables(workers: int = 24) -> dict:
    """Extract every downloaded session into silver parquet tables."""
    keys = sorted(_completed_sessions())
    laps_frames, result_frames, session_rows, errors = [], [], [], []
    weather_frames, rc_frames = [], []

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        futures = {pool.submit(extract_session, y, r, s): (y, r, s) for y, r, s in keys}
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            if res["ok"]:
                laps_frames.append(res["laps"])
                result_frames.append(res["results"])
                session_rows.append(res["session"])
                weather_frames.append(res["weather"])
                rc_frames.append(res["race_control"])
            else:
                errors.append(res)
            if i % 100 == 0:
                print(f"  extracted {i}/{len(keys)} sessions", flush=True)

    SILVER_DIR.mkdir(parents=True, exist_ok=True)
    laps = pd.concat(laps_frames, ignore_index=True)
    results = pd.concat(result_frames, ignore_index=True)
    sessions = pd.DataFrame(session_rows)
    laps.to_parquet(SILVER_DIR / "laps.parquet", index=False)
    results.to_parquet(SILVER_DIR / "results.parquet", index=False)
    sessions.to_parquet(SILVER_DIR / "sessions.parquet", index=False)
    pd.concat(weather_frames, ignore_index=True).to_parquet(
        SILVER_DIR / "weather.parquet", index=False
    )
    pd.concat(rc_frames, ignore_index=True).to_parquet(
        SILVER_DIR / "race_control.parquet", index=False
    )
    from pace_f1.data.compound_check import repair_silver_laps

    repair_silver_laps()  # D-89: FastF1 compounds checked against OpenF1
    from pace_f1.data.stint_lag import repair_silver_laps as realign_lagged_stints

    realign_lagged_stints()  # D-116: tyre changes the feed records laps after the stop

    summary = {
        "sessions_ok": len(session_rows),
        "sessions_error": len(errors),
        "lap_rows": len(laps),
        "result_rows": len(results),
        "errors": errors[:10],
    }
    with open(MANIFEST_DIR / "silver_build_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    return summary

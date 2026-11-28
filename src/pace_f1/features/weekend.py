"""Weekend-evidence features per (year, round, driver) and the race-pace target.

All deficits are % gaps to the best driver in the same session/event, so they
are circuit-scale-free. The race target uses only valid dry laps.
"""

from __future__ import annotations

import pandas as pd

from pace_f1.settings import SILVER_DIR

MIN_RACE_CLEAN_LAPS = 10
MIN_LONGRUN_LAPS = 5
MIN_SPRINT_CLEAN_LAPS = 8

KEYS = ["year", "round", "driver_id"]


def _deficit_pct(medians: pd.Series) -> pd.Series:
    return (medians / medians.min() - 1.0) * 100.0


def _best_lap_deficit(laps: pd.DataFrame, session_id: str, colname: str) -> pd.DataFrame:
    q = laps[
        (laps["session_id"] == session_id)
        & ~laps["deleted"]
        & laps["lap_time_s"].notna()
    ]
    g = q.groupby(KEYS)["lap_time_s"].min().to_frame("best")
    g[colname] = g.groupby(["year", "round"])["best"].transform(_deficit_pct)
    return g[[colname]].reset_index()


def _longrun_deficit(stints: pd.DataFrame, session_id: str, colname: str) -> pd.DataFrame:
    fp = stints[
        (stints["session_id"] == session_id)
        & (stints["n_valid_laps"] >= MIN_LONGRUN_LAPS)
        & stints["median_valid_pace_s"].notna()
    ]
    drv = fp.groupby(KEYS)["median_valid_pace_s"].min().to_frame("longrun")
    drv[colname] = drv.groupby(["year", "round"])["longrun"].transform(_deficit_pct)
    return drv[[colname]].reset_index()


def _race_pace_deficit(
    laps: pd.DataFrame, session_id: str, colname: str, min_laps: int
) -> pd.DataFrame:
    r = laps[(laps["session_id"] == session_id) & laps["is_valid_for_pace"]]
    g = r.groupby(KEYS)["lap_time_s"].agg(["median", "size"])
    g = g[g["size"] >= min_laps]
    g[colname] = g.groupby(["year", "round"])["median"].transform(_deficit_pct)
    return g[colname].reset_index()


def build_weekend_features() -> pd.DataFrame:
    """One row per (year, round, driver) with weekend evidence + race target."""
    laps = pd.read_parquet(SILVER_DIR / "laps_clean.parquet")
    stints = pd.read_parquet(SILVER_DIR / "stints.parquet")
    results = pd.read_parquet(SILVER_DIR / "results.parquet")

    df = _race_pace_deficit(laps, "R", "race_deficit", MIN_RACE_CLEAN_LAPS)
    df = df.merge(_best_lap_deficit(laps, "Q", "quali_deficit"), on=KEYS, how="left")
    for sq_id in ("SQ", "SS"):
        part = _best_lap_deficit(laps, sq_id, "part")
        df = df.merge(part, on=KEYS, how="left")
        df["sq_deficit"] = (
            df["sq_deficit"].fillna(df.pop("part")) if "sq_deficit" in df else df.pop("part")
        )
    for fp_id in ("FP1", "FP2", "FP3"):
        df = df.merge(
            _longrun_deficit(stints, fp_id, f"{fp_id.lower()}_longrun"), on=KEYS, how="left"
        )
    df = df.merge(
        _race_pace_deficit(laps, "S", "sprint_deficit", MIN_SPRINT_CLEAN_LAPS),
        on=KEYS,
        how="left",
    )

    grid = results[results["session_id"] == "R"][KEYS + ["grid_position"]]
    df = df.merge(grid, on=KEYS, how="left")
    meta = laps[["year", "round", "event_format", "event_name", "is_wet_session", "session_id"]]
    race_meta = meta[meta["session_id"] == "R"].drop_duplicates(["year", "round"])
    df = df.merge(race_meta.drop(columns="session_id"), on=["year", "round"], how="left")
    df["is_sprint_format"] = df["event_format"].str.startswith("sprint").astype(int)
    df["fp_longrun_mean"] = df[["fp1_longrun", "fp2_longrun", "fp3_longrun"]].mean(axis=1)
    return df

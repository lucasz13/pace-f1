"""Event-resolved timing streams (PACE-F1 v2, Aim A1).

The v1 pipeline is lap-indexed: a lap carries a `track_status` string that
aggregates everything that happened during it. The neutralisation decision does
not live at that resolution. A car approaching the pit entry has to commit
within seconds of a yellow, long before the lap ends and often before the safety
car is even declared, so a lap-indexed state cannot represent the decision at
all (v2 plan §2.1).

These streams already exist locally. The FastF1 cache under `data/raw` holds,
for every session ingested, a `track_status_data` object whose timestamps are
sub-second and expressed on the **same session-relative clock as the lap table**,
plus a `session_info` object carrying the UTC anchor. Neither was ever
normalised, because v1 had no use for them. Nothing here needs a download.

Produced tables:

* `track_status_stream.parquet` — one row per status transition:
  `(year, round, session_id, t_s, status, message)`, `t_s` in session seconds.
* `session_meta.parquet` — one row per session: UTC start, GMT offset, and the
  offset that maps session seconds to UTC.
* `neutralisations.parquet` — one row per neutralisation period, derived from
  the stream: type, start and end in session seconds, duration, and the laps it
  spans for the leader.

Status codes follow the timing feed: 1 all clear, 2 yellow, 4 safety car,
5 red, 6 virtual safety car deployed, 7 virtual safety car ending.
"""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pace_f1.settings import DATA_DIR, SILVER_DIR

CACHE_DIR = DATA_DIR / "raw" / "fastf1_cache"
STATUS_NAMES = {"1": "clear", "2": "yellow", "4": "safety_car", "5": "red",
                "6": "vsc_deployed", "7": "vsc_ending"}
NEUTRALISING = {"4": "SC", "6": "VSC", "5": "RED"}
SESSION_DIR_TO_ID = {"Race": "R", "Sprint": "S", "Qualifying": "Q",
                     "Sprint_Qualifying": "SQ", "Sprint_Shootout": "SS",
                     "Practice_1": "FP1", "Practice_2": "FP2", "Practice_3": "FP3"}


@dataclass(frozen=True)
class CachedSession:
    path: Path
    year: int
    session_id: str
    event_slug: str


def _load(path: Path):
    """Read one FastF1 cache object, unwrapping its {'data': ...} envelope."""
    with open(path, "rb") as fh:
        obj = pickle.load(fh)
    return obj["data"] if isinstance(obj, dict) and "data" in obj else obj


def discover(cache_dir: Path = CACHE_DIR) -> list[CachedSession]:
    """Every cached session directory, with its year, session id and event slug."""
    out = []
    for year_dir in sorted(cache_dir.glob("[0-9][0-9][0-9][0-9]")):
        for event_dir in sorted(year_dir.iterdir()):
            if not event_dir.is_dir():
                continue
            slug = re.sub(r"^\d{4}-\d{2}-\d{2}_", "", event_dir.name)
            for sess_dir in sorted(event_dir.iterdir()):
                if not sess_dir.is_dir():
                    continue
                name = re.sub(r"^\d{4}-\d{2}-\d{2}_", "", sess_dir.name)
                sid = SESSION_DIR_TO_ID.get(name)
                if sid is None:
                    continue
                out.append(CachedSession(sess_dir, int(year_dir.name), sid, slug))
    return out


def _round_lookup() -> dict[tuple[int, str], int]:
    """Map (year, event slug) to round number using the silver sessions table.

    The cache is keyed by event name, the rest of the project by round. Matching
    on a normalised slug avoids hard-coding a calendar.
    """
    sess = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
    out = {}
    for _, r in sess[["year", "round", "event_name"]].drop_duplicates().iterrows():
        out[(int(r["year"]), norm(r["event_name"]))] = int(r["round"])
    return out


def build_streams(cache_dir: Path = CACHE_DIR, session_ids: tuple[str, ...] = ("R", "S")
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalise the cached track-status and session-info objects."""
    rounds = _round_lookup()
    norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
    status_rows, meta_rows, missing = [], [], []
    for cs in discover(cache_dir):
        if cs.session_id not in session_ids:
            continue
        rnd = rounds.get((cs.year, norm(cs.event_slug.replace("_", " "))))
        if rnd is None:
            missing.append((cs.year, cs.event_slug))
            continue
        key = {"year": cs.year, "round": rnd, "session_id": cs.session_id}

        ts_path = cs.path / "track_status_data.ff1pkl"
        if ts_path.exists():
            ts = _load(ts_path)
            for t, st, msg in zip(ts["Time"], ts["Status"], ts.get("Message", [""] * len(ts["Time"]))):
                status_rows.append({**key, "t_s": float(pd.Timedelta(t).total_seconds()),
                                    "status": str(st), "status_name": STATUS_NAMES.get(str(st), "unknown"),
                                    "message": str(msg)})

        si_path = cs.path / "session_info.ff1pkl"
        if si_path.exists():
            si = _load(si_path)
            try:
                start_local = pd.Timestamp(si["StartDate"])
                gmt = pd.Timedelta(si["GmtOffset"])
                meta_rows.append({**key, "start_local": start_local, "gmt_offset": gmt,
                                  "start_utc": start_local - gmt,
                                  "end_utc": pd.Timestamp(si["EndDate"]) - gmt})
            except (KeyError, ValueError, TypeError):
                pass

    status = pd.DataFrame(status_rows).sort_values(["year", "round", "session_id", "t_s"])
    meta = pd.DataFrame(meta_rows).sort_values(["year", "round", "session_id"])
    if missing:
        print(f"streams: {len(set(missing))} cached events had no round match, e.g. {sorted(set(missing))[:3]}")
    return status.reset_index(drop=True), meta.reset_index(drop=True)


def neutralisations(status: pd.DataFrame) -> pd.DataFrame:
    """Collapse the status stream into one row per neutralisation period.

    A period runs from the transition into a neutralising status until the next
    transition to a different one. VSC deployment (6) and VSC ending (7) are
    treated as one VSC period; a safety car that follows a VSC without an
    intervening green is recorded as a separate, later period so the escalation
    sequence stays visible.
    """
    out = []
    for key, g in status.groupby(["year", "round", "session_id"], sort=True):
        g = g.sort_values("t_s").reset_index(drop=True)
        cur, start = None, None
        for _, row in g.iterrows():
            kind = NEUTRALISING.get(row["status"])
            kind = "VSC" if row["status"] == "7" and cur == "VSC" else kind
            if kind != cur:
                if cur is not None:
                    out.append({"year": key[0], "round": key[1], "session_id": key[2],
                                "kind": cur, "start_s": start, "end_s": row["t_s"],
                                "duration_s": row["t_s"] - start,
                                "ended_at_stream_end": False})
                cur, start = kind, row["t_s"]
        if cur is not None:
            # the stream ends while still neutralised: the race finished under it.
            # Close the period at the last known timestamp and flag it, rather than
            # leaving a NaN duration that would silently drop from any aggregate.
            last = float(g["t_s"].iloc[-1])
            out.append({"year": key[0], "round": key[1], "session_id": key[2], "kind": cur,
                        "start_s": start, "end_s": last, "duration_s": last - start,
                        "ended_at_stream_end": True})
    df = pd.DataFrame(out)
    if not len(df):
        return df
    df = df[df["kind"].notna()].reset_index(drop=True)
    df["ended_at_stream_end"] = df.get("ended_at_stream_end", False).fillna(False).astype(bool)
    return df


def _v1_silver_races() -> set[tuple[int, int]]:
    """(year, round) race sessions that reached the v1 lap tables."""
    laps = pd.read_parquet(SILVER_DIR / "laps.parquet", columns=["year", "round", "session_id"])
    laps = laps[laps["session_id"] == "R"]
    return {(int(y), int(r)) for y, r in laps[["year", "round"]].drop_duplicates().values}


def _mark_v1(df: pd.DataFrame, in_v1: set[tuple[int, int]]) -> pd.DataFrame:
    """Flag rows whose race has lap-derived data in the v1 silver tables.

    A1 covers events that v1 cannot: the 2018 Italian GP has a clean status
    stream but corrupt timing data (D-34), so it supports event-level work and
    no lap-derived work at all. Making the join explicit stops an A1 table being
    silently joined to v1 features that do not exist for some of its rows.
    """
    if not len(df):
        return df
    df = df.copy()
    df["in_v1_silver"] = [(int(y), int(r)) in in_v1 for y, r in zip(df["year"], df["round"])]
    return df


def write(out_dir: Path = SILVER_DIR) -> dict[str, int]:
    status, meta = build_streams()
    ev = neutralisations(status)
    in_v1 = _v1_silver_races()
    status, meta, ev = (_mark_v1(x, in_v1) for x in (status, meta, ev))
    out_dir.mkdir(parents=True, exist_ok=True)
    status.to_parquet(out_dir / "track_status_stream.parquet", index=False)
    meta.to_parquet(out_dir / "session_meta.parquet", index=False)
    ev.to_parquet(out_dir / "neutralisations.parquet", index=False)
    return {"status_rows": len(status), "sessions": len(meta), "neutralisations": len(ev),
            "races_event_level": int(status[status.session_id == "R"].groupby(["year", "round"]).ngroups),
            "races_with_v1_laps": int(status[(status.session_id == "R") & status.in_v1_silver]
                                      .groupby(["year", "round"]).ngroups)}


def status_at(stream: pd.DataFrame, t_s: float) -> pd.Series | None:
    """The track status in force at `t_s`, using only rows published at or before it.

    The leak rule of v2 plan §2.2 in its most basic form: every feature at
    decision time `t` carries `max_feature_time <= t`. Reading the status with a
    plain nearest-row lookup would quietly use the *next* transition, which is
    exactly the future information the advisor must not have.
    """
    past = stream[stream["t_s"] <= t_s]
    return None if past.empty else past.iloc[-1]


def escalation_sequences(status: pd.DataFrame, session_id: str = "R",
                         window_s: float = 300.0) -> pd.DataFrame:
    """For each yellow, what it escalated into within `window_s`, and how fast.

    Reads the track-status sequence only. Permitted before the A3 outcome freeze
    lifts (D-28 item F): no pitting or finishing-position column is touched.
    """
    out = []
    s = status[status["session_id"] == session_id]
    for key, g in s.groupby(["year", "round"], sort=True):
        g = g.sort_values("t_s").reset_index(drop=True)
        for i, row in g.iterrows():
            if row["status"] != "2":
                continue
            later = g[(g["t_s"] > row["t_s"]) & (g["t_s"] <= row["t_s"] + window_s)]
            to_vsc = later[later["status"] == "6"]
            to_sc = later[later["status"] == "4"]
            to_red = later[later["status"] == "5"]
            out.append({"year": key[0], "round": key[1], "yellow_t_s": row["t_s"],
                        "escalated_vsc": len(to_vsc) > 0, "escalated_sc": len(to_sc) > 0,
                        "escalated_red": len(to_red) > 0,
                        "secs_to_vsc": float(to_vsc.iloc[0]["t_s"] - row["t_s"]) if len(to_vsc) else float("nan"),
                        "secs_to_sc": float(to_sc.iloc[0]["t_s"] - row["t_s"]) if len(to_sc) else float("nan")})
    return pd.DataFrame(out)

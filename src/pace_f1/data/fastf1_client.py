"""FastF1 ingestion into the immutable raw cache, with a resumable manifest.

Raw zone policy (study design §3.4): the FastF1 cache is the immutable raw
store; it is never edited. Each session download is recorded in a JSONL
manifest so bulk runs are resumable and every source error is documented.
"""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import fastf1
from fastf1.exceptions import RateLimitExceededError

from pace_f1.data.schedule import SessionRef, iter_sessions
from pace_f1.settings import FASTF1_CACHE_DIR, MANIFEST_DIR

DOWNLOAD_LOG = MANIFEST_DIR / "fastf1_download_log.jsonl"


def enable_cache(cache_dir: Path = FASTF1_CACHE_DIR) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))


def _load_completed(log_path: Path = DOWNLOAD_LOG) -> set[str]:
    done: set[str] = set()
    if log_path.exists():
        with open(log_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("status") == "ok":
                    done.add(rec["key"])
    return done


def _append_log(record: dict, log_path: Path = DOWNLOAD_LOG) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def download_session(ref: SessionRef, telemetry: bool = False) -> dict:
    """Download one session into the cache; return a manifest record."""
    started = time.time()
    record: dict = {
        **asdict(ref),
        "key": ref.key,
        "telemetry": telemetry,
        "ts": datetime.now(UTC).isoformat(),
    }
    try:
        session = fastf1.get_session(ref.year, ref.round, ref.session_id)
        session.load(
            laps=True,
            telemetry=telemetry,
            weather=True,
            messages=True,
        )
        laps = session.laps
        record.update(
            status="ok",
            laps=0 if laps is None else len(laps),
            drivers=0 if laps is None else int(laps["Driver"].nunique()),
            total_laps=getattr(session, "total_laps", None),
        )
    except RateLimitExceededError as exc:
        record.update(status="rate_limited", error=str(exc))
    except Exception as exc:  # noqa: BLE001 — every source error must be recorded, not raised
        record.update(
            status="error",
            error=f"{type(exc).__name__}: {exc}",
            trace=traceback.format_exc(limit=3),
        )
    record["duration_s"] = round(time.time() - started, 2)
    return record


def download_events(
    years: list[int],
    sessions: list[str],
    events: list[dict] | None = None,
    telemetry: bool = False,
    resume: bool = True,
    pause_s: float = 1.0,
    log_path: Path = DOWNLOAD_LOG,
) -> dict:
    """Download all matching sessions. Resumable via the JSONL manifest.

    events: optional explicit subset, e.g. [{"year": 2024, "round": 16}].
    """
    enable_cache()
    refs = iter_sessions(years, sessions=sessions, past_only=True)
    if events:
        wanted = {(e["year"], e["round"]) for e in events}
        refs = [r for r in refs if (r.year, r.round) in wanted]

    done = _load_completed(log_path) if resume else set()
    summary = {"total": len(refs), "skipped": 0, "ok": 0, "error": 0}
    rate_limit_wait_s = 900  # API budget is 500 calls/h (sliding window); wait and retry
    for ref in refs:
        if ref.key in done:
            summary["skipped"] += 1
            continue
        while True:
            record = download_session(ref, telemetry=telemetry)
            if record["status"] != "rate_limited":
                break
            print(
                f"[ wait] {ref.key} rate limit hit; sleeping {rate_limit_wait_s}s",
                flush=True,
            )
            time.sleep(rate_limit_wait_s)
        _append_log(record, log_path)
        summary[record["status"]] += 1
        print(
            f"[{record['status']:>5}] {ref.key} {ref.event_name} "
            f"({record.get('laps', '-')} laps, {record['duration_s']}s)",
            flush=True,
        )
        time.sleep(pause_s)
    return summary

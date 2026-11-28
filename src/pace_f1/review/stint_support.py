"""Published pre-race stint guidance, separate from observed race outcomes."""

from __future__ import annotations

import json
from functools import lru_cache

from pace_f1.settings import PROJECT_ROOT


@lru_cache(maxsize=64)
def published_support(event_id: str, total_laps: int) -> dict[str, int]:
    """Compound tyre-age support inferred from an archived pre-race strategy."""
    try:
        year, rnd = (int(n) for n in event_id.split("_"))
    except ValueError:
        return {}
    path = PROJECT_ROOT / "data" / "stint_support" / f"{year}_R{rnd:02d}.json"
    if not path.exists():
        return {}
    report = json.loads(path.read_text(encoding="utf-8"))
    if (report.get("schema") != "pace_published_stint_support/1"
            or (report.get("year"), report.get("round")) != (year, rnd)
            or not report.get("published_before_race")
            or report.get("race_laps") != total_laps):
        raise ValueError(f"invalid published stint support: {path}")
    earliest = report.get("medium_to_hard_earliest_pit_lap")
    if not isinstance(earliest, int) or not 1 <= earliest < total_laps:
        raise ValueError(f"invalid medium-to-hard window in {path}")
    return {"HARD": total_laps - earliest}

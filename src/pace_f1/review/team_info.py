"""Information only the team had at a decision (D-113), from `configs/team_info.yaml`."""

from __future__ import annotations

from functools import lru_cache

import yaml

from pace_f1.settings import PROJECT_ROOT

PATH = PROJECT_ROOT / "configs" / "team_info.yaml"
EFFECTS = ("must_stop", "note", "tyre_life")
COMPOUNDS = ("SOFT", "MEDIUM", "HARD")


@lru_cache(maxsize=1)
def _entries() -> tuple[dict, ...]:
    if not PATH.exists():
        return ()
    out = []
    for e in (yaml.safe_load(PATH.read_text(encoding="utf-8")) or {}).get("entries") or []:
        for f in ("id", "year", "round", "driver", "known_from_lap", "kind", "effect", "source"):
            if e.get(f) in (None, ""):
                raise ValueError(f"team_info entry {e.get('id')}: missing {f}")
        if e["effect"] not in EFFECTS:
            raise ValueError(f"team_info entry {e['id']}: effect must be one of {EFFECTS}")
        if e["effect"] == "tyre_life":
            ml = e.get("max_laps") or {}
            if not ml or any(c not in COMPOUNDS or int(v) <= 0 for c, v in ml.items()):
                raise ValueError(f"team_info entry {e['id']}: tyre_life needs max_laps per compound")
        out.append(dict(e))
    return tuple(out)


def team_info_at(year: int, rnd: int, driver: str, lap: int) -> list[dict]:
    """Entries the team knew at the decision on `lap` (known_from_lap <= lap <= until_lap).

    `driver` may be "*" in an entry (every car of the team is not modelled: use one
    entry per driver, or "*" for the whole field). A tyre-life entry holds to the
    end of the race unless `until_lap` says otherwise; the others hold on one lap.
    """
    def until(e):
        return e.get("until_lap", 10_000 if e["effect"] == "tyre_life" else e["known_from_lap"])
    return [e for e in _entries()
            if e["year"] == year and e["round"] == rnd and e["driver"] in (driver, "*")
            and e["known_from_lap"] <= lap <= until(e)]


def tyre_life(info: list[dict]) -> dict[str, int]:
    """The team's expected maximum stint per compound (later entries win)."""
    out: dict[str, int] = {}
    for e in info:
        if e["effect"] == "tyre_life":
            out.update({c: int(v) for c, v in e["max_laps"].items()})
    return out


def must_stop(info: list[dict]) -> dict | None:
    return next((e for e in info if e["effect"] == "must_stop"), None)


def sentence(e: dict) -> str:
    """The brief's key point for an entry."""
    when = (f"public only from lap {e['public_from_lap']}" if e.get("public_from_lap")
            and e["public_from_lap"] > e["known_from_lap"] else "public")
    if e["effect"] == "tyre_life":
        laps = ", ".join(f"{c.lower()} {v}" for c, v in e["max_laps"].items())
        return f"Tyre life from the team: up to {laps} laps per set (team information)."
    head = {"puncture": "Suspected puncture", "damage": "Car damage"}.get(e["kind"], e["kind"].replace("_", " ").capitalize())
    tail = " Staying out is not an option." if e["effect"] == "must_stop" else ""
    return f"{head} (team information, {when}).{tail}"

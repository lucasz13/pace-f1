"""New dry tyre sets a car still has at a decision (D-82/D-83/D-88).

From the author's blind review (2024 China, Alonso): "ALO only has 1 soft and 2
mediums for the main race", which the engine's standard allocation does not
see. Since 2023 the weekend allocation is fixed by format, so the new sets left
are sourced from Pirelli's published pre-race sheet when transcribed, minus
sets first fitted new in the race before the decision lap. Without a sheet
(D-88), the new sets are reconstructed from practice, sprint and qualifying use,
counting an FP1 stand-in's running against the race driver whose car it was.
The reconstruction matched 175/180 sheet counts on weekends with sound tyre
data; every miss over-stated the sets left. A weekend whose opening session has
implausible tyre ages (2024 Imola FP1), or an ambiguous FP1 stand-in, is not
reconstructed. Retained used sets need the sheet; their age can sometimes be
established before the decision.

Before 2023 teams chose their own mix: there the answer is None ("not known"). 2026 keeps
the 2023-25 allocation (13 sets 2H/3M/8S, sprint 12 sets 2H/4M/6S; Formula1.com tyre previews,
Australia and Miami 2026), encoded by D-117; the reconstruction is not yet checked against 2026
sheets.
"""

from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from pace_f1.settings import PROJECT_ROOT, SILVER_DIR

DRY = ("SOFT", "MEDIUM", "HARD")
STANDARD = {"HARD": 2, "MEDIUM": 3, "SOFT": 8}
SPRINT = {"HARD": 2, "MEDIUM": 4, "SOFT": 6}
ATA_2023 = {"HARD": 3, "MEDIUM": 4, "SOFT": 4}       # alternative allocation trial, 11 sets
ATA_EVENTS = {(2023, 11), (2023, 14)}                 # Hungary, Italy
YEARS = range(2023, 2027)                             # 2026: D-117


@lru_cache(maxsize=64)
def published_race_sets(year: int, rnd: int, driver: str) -> dict | None:
    """Pirelli's pre-race new/used counts, if a sourced sheet has been transcribed."""
    path = PROJECT_ROOT / "data" / "tyre_inventory" / f"{year}_R{rnd:02d}.json"
    if not path.exists():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema") != "pace_published_race_tyres/1" or (report["year"], report["round"]) != (year, rnd):
        raise ValueError(f"invalid published tyre inventory: {path}")
    counts = report["drivers"].get(driver)
    if counts is None:
        return None
    if len(counts) != 6 or any(not isinstance(n, int) or n < 0 for n in counts):
        raise ValueError(f"invalid tyre counts for {driver} in {path}")
    return {"new": dict(zip(DRY, (counts[4], counts[2], counts[0]))),
            "used": dict(zip(DRY, (counts[5], counts[3], counts[1]))),
            "source": report["source"]}


@lru_cache(maxsize=8)
def _weekend(year: int, rnd: int) -> pd.DataFrame:
    return pd.read_parquet(SILVER_DIR / "laps.parquet",
                           columns=["driver_id", "team_id", "session_id", "stint_id", "compound",
                                    "fresh_tyre", "lap_number", "tyre_life", "event_format"],
                           filters=[("year", "==", year), ("round", "==", rnd)])


@lru_cache(maxsize=64)
def weekend_data_ok(year: int, rnd: int) -> bool:
    """False when several cars 'start' the weekend on a dry set over 3 laps old.

    No car can, so the session's tyre ages are corrupt (2024 Imola FP1 opens at
    11-12 laps with no fresh flags) and practice use cannot be counted.
    """
    W = _weekend(year, rnd)
    fp1 = W[(W.session_id == "FP1") & W.compound.isin(DRY)]
    if fp1.empty:
        return False
    first = fp1.sort_values("lap_number").groupby("driver_id").first()
    return int((first.tyre_life > 3).sum()) < 3


@lru_cache(maxsize=64)
def fp1_stand_ins(year: int, rnd: int) -> dict[str, str | None]:
    """Race driver -> the FP1 driver whose running used that car's allocation.

    Only race drivers absent from FP1 appear; None when the team's stand-ins
    cannot be matched one to one (the race driver's practice use is unknown).
    """
    W = _weekend(year, rnd)[["driver_id", "team_id", "session_id"]].drop_duplicates()
    out: dict[str, str | None] = {}
    for _, g in W.groupby("team_id"):
        race = set(g[g.session_id == "R"].driver_id)
        fp1 = set(g[g.session_id == "FP1"].driver_id)
        missing, subs = sorted(race - fp1), sorted(fp1 - race)
        if not missing:
            continue
        if len(missing) == 1 and len(subs) == 1:
            out[missing[0]] = subs[0]
        else:
            out.update(dict.fromkeys(missing))
    return out


def _practice_drivers(year: int, rnd: int, driver: str) -> tuple[str, ...]:
    sub = fp1_stand_ins(year, rnd).get(driver)
    return (driver,) if sub is None else (driver, sub)


def inventory_source(year: int, rnd: int, driver: str) -> str | None:
    """'pirelli_sheet', 'weekend_reconstruction', or None when neither is sound."""
    from pace_f1.data.compound_check import compound_conflicts

    if published_race_sets(year, rnd, driver) is not None:
        return "pirelli_sheet"
    if allocation(year, rnd) is None or not weekend_data_ok(year, rnd):
        return None
    stand_ins = fp1_stand_ins(year, rnd)
    if driver in stand_ins and stand_ins[driver] is None:
        return None
    if compound_conflicts(year, rnd, _practice_drivers(year, rnd, driver),
                          ("FP1", "FP2", "FP3", "SQ", "SS", "S", "Q")):
        return None                    # a practice set's compound is disputed (D-89)
    return "weekend_reconstruction"


def allocation(year: int, rnd: int) -> dict[str, int] | None:
    if year not in YEARS:
        return None
    if (year, rnd) in ATA_EVENTS:
        return dict(ATA_2023)
    fmt = _weekend(year, rnd).event_format.dropna()
    return dict(SPRINT if len(fmt) and str(fmt.iat[0]).startswith("sprint") else STANDARD)


def new_sets_left(year: int, rnd: int, driver: str, lap: int) -> dict[str, int] | None:
    """New sets per dry compound before the stop at the end of `lap` (None: not known)."""
    source = inventory_source(year, rnd, driver)
    if source is None:
        return None
    published = published_race_sets(year, rnd, driver)
    alloc = published["new"] if published is not None else allocation(year, rnd)
    W = _weekend(year, rnd)
    W = W[W.compound.isin(DRY)]
    practice = W[W.driver_id.isin(_practice_drivers(year, rnd, driver)) & (W.session_id != "R")]
    before = practice.iloc[:0] if published is not None else practice
    race = W[(W.driver_id == driver) & (W.session_id == "R") & (W.lap_number <= lap)]
    first = pd.concat([before, race]).sort_values(["driver_id", "session_id", "stint_id", "lap_number"])
    first = first.groupby(["driver_id", "session_id", "stint_id"]).first()
    used = first[first.fresh_tyre.fillna(False).astype(bool)].compound.value_counts()
    return {c: max(0, alloc[c] - int(used.get(c, 0))) for c in DRY}


def unmodelled_future_used_stints(year: int, rnd: int, driver: str, decision_lap: int) -> list[tuple[int, str]]:
    """Actual future dry stints fitted on a used set, for baseline validation.

    This is only an abstention check. Future race use must never create a
    decision-time tyre option: the pre-race sheet determines availability.
    A stop at the end of decision_lap begins its stint on the following lap.
    """
    W = _weekend(year, rnd)
    race = W[(W.driver_id == driver) & (W.session_id == "R") & W.compound.isin(DRY)]
    first = race.sort_values("lap_number").drop_duplicates("stint_id")
    later = first[first.lap_number > decision_lap]
    return [(int(row.lap_number), str(row.compound)) for row in later.itertuples()
            if pd.isna(row.fresh_tyre) or not bool(row.fresh_tyre)]


@lru_cache(maxsize=2048)
def uniform_retained_used_age(year: int, rnd: int, driver: str, compound: str,
                              decision_lap: int) -> int | None:
    """Prior completed laps when *every* retained used set has the same age.

    We require a published used-set count, exactly that many distinct practice
    stints first fitted new, no unidentified reuse in practice, and no race fit
    of this compound before the decision. Otherwise the retained set cannot be
    assigned an age at a candidate stop without guessing. The later race stint is
    deliberately excluded from the age calculation.
    """
    sheet = published_race_sets(year, rnd, driver)
    if sheet is None or sheet["used"].get(compound, 0) == 0:
        return None
    W = _weekend(year, rnd)
    W = W[W.compound == compound]
    race_before = W[(W.driver_id == driver) & (W.session_id == "R") & (W.lap_number < decision_lap)]
    if not race_before.empty:
        return None
    if driver in fp1_stand_ins(year, rnd) and fp1_stand_ins(year, rnd)[driver] is None:
        return None
    practice = W[W.driver_id.isin(_practice_drivers(year, rnd, driver)) & (W.session_id != "R")]
    first = (practice.sort_values("lap_number")
             .drop_duplicates(["driver_id", "session_id", "stint_id"]))
    if first.empty or first.fresh_tyre.isna().any() or not first.fresh_tyre.astype(bool).all():
        return None
    if len(first) != sheet["used"][compound]:
        return None
    ages = practice.groupby(["driver_id", "session_id", "stint_id"]).tyre_life.max()
    if ages.isna().any() or (ages < 1).any() or (ages % 1 != 0).any():
        return None
    unique = ages.astype(int).unique()
    return int(unique[0]) if len(unique) == 1 else None


def race_fitted_sets(year: int, rnd: int, driver: str,
                     decision_lap: int) -> list[tuple[int, str, int | None]]:
    """The car's own dry fits from `decision_lap` on, from the race record (D-108).

    One (stop lap, compound, age) per fit, the stop lap being the lap before the
    stint's first lap (a stop at the end of `decision_lap` is included). Age is
    the completed laps before the fit: 0 for a set marked new, else the tyre
    life on the stint's first lap minus one; None when a used set has no
    recorded tyre life. The set and its age are facts from before the race that
    the team knew; only the choice of set comes from later.
    """
    W = _weekend(year, rnd)
    race = W[(W.driver_id == driver) & (W.session_id == "R") & W.compound.isin(DRY)]
    first = race.sort_values("lap_number").drop_duplicates("stint_id")
    out = []
    for row in first[first.lap_number > decision_lap].itertuples():
        if not pd.isna(row.fresh_tyre) and bool(row.fresh_tyre):
            age = 0
        elif pd.isna(row.tyre_life) or row.tyre_life < 1:
            age = None
        else:
            age = int(row.tyre_life) - 1
        out.append((int(row.lap_number) - 1, str(row.compound), age))
    return out


def future_dry_fits(year: int, rnd: int, driver: str,
                    decision_lap: int) -> list[tuple[int, str, bool | None]]:
    """Recorded future dry stop lap, compound and fresh/used flag; validation only."""
    W = _weekend(year, rnd)
    race = W[(W.driver_id == driver) & (W.session_id == "R") & W.compound.isin(DRY)]
    first = race.sort_values("lap_number").drop_duplicates("stint_id")
    later = first[first.lap_number > decision_lap]
    return [(int(row.lap_number) - 1, str(row.compound),
             None if pd.isna(row.fresh_tyre) else bool(row.fresh_tyre))
            for row in later.itertuples()]

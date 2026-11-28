"""Rule-template strategies (README §11, step 1).

The templates a race engineer would actually name: one stop, two stops, three
stops, offset (early or late) variants, and the tyre orders that appear in real
races. Pit laps are expressed as fractions of race distance so a template
transfers between a 44-lap and a 78-lap event.

These are the baseline the search planners must beat, and they are also the
sanity check on the search: if enumeration cannot find anything better than
"two stops, evenly spaced", something is wrong with the search, not the race.
"""

from __future__ import annotations

from pace_f1.sim.state import CarInputs, RaceInputs, Strategy

# (name, pit fractions, compounds fitted at each stop)
TEMPLATES: list[tuple[str, tuple[float, ...], tuple[str, ...]]] = [
    ("1-stop early hard", (0.35,), ("HARD",)),
    ("1-stop balanced hard", (0.50,), ("HARD",)),
    ("1-stop late hard", (0.62,), ("HARD",)),
    ("1-stop balanced medium", (0.50,), ("MEDIUM",)),
    ("2-stop even M-H", (0.33, 0.66), ("MEDIUM", "HARD")),
    ("2-stop even H-M", (0.33, 0.66), ("HARD", "MEDIUM")),
    ("2-stop front-loaded", (0.25, 0.55), ("MEDIUM", "HARD")),
    ("2-stop back-loaded", (0.42, 0.72), ("HARD", "MEDIUM")),
    ("2-stop soft finish", (0.35, 0.70), ("MEDIUM", "SOFT")),
    ("3-stop aggressive", (0.24, 0.48, 0.72), ("SOFT", "MEDIUM", "HARD")),
    ("3-stop soft-heavy", (0.22, 0.45, 0.70), ("SOFT", "SOFT", "MEDIUM")),
]


def _to_laps(fracs: tuple[float, ...], total_laps: int) -> tuple[int, ...]:
    laps: list[int] = []
    for f in fracs:
        lap = max(1, min(total_laps - 1, round(f * total_laps)))
        if laps and lap <= laps[-1]:
            lap = laps[-1] + 1
        if lap < total_laps:
            laps.append(lap)
    return tuple(laps)


def rule_templates(
    race: RaceInputs, car: CarInputs, include_illegal: bool = False
) -> dict[str, Strategy]:
    """Instantiate the named templates for one car, dropping illegal ones.

    Legality depends on the car: a template that fits MEDIUM is illegal for a
    car that started on MEDIUM and has no second compound available, so the set
    of usable templates genuinely differs per driver.
    """
    from pace_f1.sim.scalar_engine import legal_strategy

    out: dict[str, Strategy] = {}
    for name, fracs, comps in TEMPLATES:
        laps = _to_laps(fracs, race.total_laps)
        if len(laps) != len(comps):
            continue
        strat = Strategy(stops=tuple(zip(laps, comps)))
        if include_illegal or legal_strategy(race, car, strat):
            out[name] = strat
    return out

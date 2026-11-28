"""The frozen known-case set, as keys the development tooling can mask (D-71).

The reviewer is never tuned on these cases. Development summaries drop every
(season, round, driver) that appears in `docs/known_cases_v5_FROZEN.md`, dry
or wet, so nothing about them is seen before V1 is run on the frozen reviewer.
"""

from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

from pace_f1.settings import PROJECT_ROOT

FROZEN = PROJECT_ROOT / "docs" / "known_cases_v5_FROZEN.md"
_ROW = re.compile(r"^\|\s*(\w+)\s*\|\s*(\d{4})\s+R(\d+)[^|]*\|\s*([A-Z, ]+?)\s*/")


@lru_cache(maxsize=1)
def known_cases() -> pd.DataFrame:
    rows = []
    for line in FROZEN.read_text(encoding="utf-8").splitlines():
        m = _ROW.match(line.replace("**", ""))
        if not m:
            continue
        cid, year, rnd, cars = m.groups()
        for d in (c.strip() for c in cars.split(",")):
            if d:
                rows.append({"case": cid, "year": int(year), "round": int(rnd), "driver_id": d})
    return pd.DataFrame(rows)


def mask_known(df: pd.DataFrame) -> pd.DataFrame:
    """`df` without rows for any known-case (year, round, driver).

    A team-scored row (`scored` = "NOR+PIA") is dropped too when any scored car
    is a known case of that race, so a case cannot leak in through its teammate.
    """
    K = known_cases()[["year", "round", "driver_id"]].drop_duplicates()
    keys = set(map(tuple, K.to_numpy()))
    def hit(r):
        cars = [r.driver_id] + (str(r.scored).split("+") if "scored" in df.columns else [])
        return any((int(r.year), int(r.round), c) in keys for c in cars)
    bad = [hit(r) for r in df.itertuples(index=False)]
    return df[[not b for b in bad]]

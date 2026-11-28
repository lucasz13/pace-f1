"""The sealed prospective set (2026 R18+; R12-R17 opened by D-117) never reaches development tables (D-69).

Every silver and gold table with a (year, round) key is checked. If one of these
fails, a builder has read the sealed cache, or someone merged the sealed set early.
"""
from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq
import pytest

from pace_f1.data import sealed
from pace_f1.settings import GOLD_DIR, SILVER_DIR

DEV_TABLES = sorted(SILVER_DIR.glob("*.parquet")) + sorted(GOLD_DIR.glob("*.parquet"))


def test_is_sealed_boundary():
    assert not sealed.is_sealed(2026, 17)
    assert sealed.is_sealed(2026, 18)
    assert sealed.is_sealed(2027, 1)
    assert not sealed.is_sealed(2025, 24)


def test_assert_unsealed_raises_on_sealed_rows():
    ok = pd.DataFrame({"year": [2025, 2026], "round": [24, 17]})
    sealed.assert_unsealed(ok)
    bad = pd.DataFrame({"year": [2026, 2026], "round": [17, 18]})
    with pytest.raises(AssertionError, match="2026 R18"):
        sealed.assert_unsealed(bad)


@pytest.mark.parametrize("path", DEV_TABLES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_dev_tables_hold_no_sealed_race(path):
    cols = set(pq.read_schema(path).names)
    if not {"year", "round"} <= cols:
        pytest.skip("no (year, round) key")
    df = pd.read_parquet(path, columns=["year", "round"]).drop_duplicates()
    sealed.assert_unsealed(df, path.name)


def test_sealed_cache_is_not_the_silver_cache():
    from pace_f1.data import streams
    from pace_f1.settings import FASTF1_CACHE_DIR

    assert sealed.SEALED_CACHE_DIR != FASTF1_CACHE_DIR
    assert sealed.SEALED_CACHE_DIR != streams.CACHE_DIR
    assert not sealed.SEALED_DIR.is_relative_to(SILVER_DIR)

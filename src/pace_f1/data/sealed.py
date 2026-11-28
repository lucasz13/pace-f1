"""The sealed prospective set (v5 plan §0, §3 V3; D-69).

2026 R12 onward is ingested before the reviewer is frozen and is not read until S3.
Sealing is physical, not a convention:

* raw downloads go to their own FastF1 cache and download log, so the silver
  pipeline (`normalize._completed_sessions`, `streams.discover`) never sees them;
* extracted tables go to `data/sealed/`, which no silver/gold builder reads;
* `manifest.json` records a sha256 per table at sealing time, so the unsealed
  data can be shown to be the data sealed;
* `assert_unsealed` lets any development table prove it holds no sealed race,
  and a test runs it over silver and gold.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from pace_f1.settings import DATA_DIR, RAW_DIR

SEALED_FROM = (2026, 18)  # (year, first sealed round); R12-R17 opened 2026-11-22 (D-117)
SEALED_DIR = DATA_DIR / "sealed" / "2026_r12plus"
SEALED_CACHE_DIR = RAW_DIR / "fastf1_cache_sealed"
SEALED_DOWNLOAD_LOG = SEALED_DIR / "download_log.jsonl"
SEALED_MANIFEST = SEALED_DIR / "manifest.json"


def is_sealed(year: int, rnd: int) -> bool:
    return (int(year), int(rnd)) >= SEALED_FROM


def sealed_mask(df: pd.DataFrame) -> pd.Series:
    y0, r0 = SEALED_FROM
    return (df["year"] > y0) | ((df["year"] == y0) & (df["round"] >= r0))


def assert_unsealed(df: pd.DataFrame, name: str = "table") -> None:
    """Raise if a development table contains any sealed race."""
    if not {"year", "round"} <= set(df.columns):
        return
    hit = df.loc[sealed_mask(df), ["year", "round"]].drop_duplicates()
    if len(hit):
        races = ", ".join(f"{int(y)} R{int(r)}" for y, r in hit.itertuples(index=False))
        raise AssertionError(f"{name} contains sealed races: {races}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

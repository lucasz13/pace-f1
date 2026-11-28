"""Every documented data gap must reproduce its stated reason (D-34).

`known_unavailable.yaml` records why each missing session is missing. Those
reasons were written once and never re-tested, and one of them was challenged on
the basis that the cache directory looked complete. File presence and size do
not establish parseability; only loading does.

Two failure modes are covered here:

* a *documented* gap whose stated reason no longer reproduces — the manifest has
  become wrong, and the session may be recoverable;
* an *undocumented* gap — a session in the cache that never reached silver and
  is not in the manifest at all, which is the silent loss the first draft of
  D-34 mistakenly believed it had found.
"""
from __future__ import annotations

import pandas as pd
import pytest
import yaml

from pace_f1.settings import DATA_DIR, SILVER_DIR

MANIFEST = DATA_DIR / "manifests" / "known_unavailable.yaml"


def _manifest():
    if not MANIFEST.exists():
        pytest.skip("known_unavailable.yaml not present")
    return yaml.safe_load(MANIFEST.read_text())["sessions"]


def _silver_keys():
    laps = pd.read_parquet(SILVER_DIR / "laps.parquet", columns=["year", "round", "session_id"])
    return {f"{int(y)}_{int(r):02d}_{s}" for y, r, s in laps.drop_duplicates().values}


def test_every_documented_gap_is_actually_absent_from_silver():
    silver = _silver_keys()
    for entry in _manifest():
        key = entry["key"]
        y, r, sid = key.split("_")
        norm = f"{int(y)}_{int(r):02d}_{sid}"
        assert norm not in silver, f"{key} is documented as unavailable but IS in silver"


@pytest.mark.slow
def test_every_documented_gap_yields_no_laps():
    """Each manifest entry must reproduce the failure that makes it a gap.

    The check is that the session yields no laps. It deliberately does not try to
    verify *why*, because the cache cannot adjudicate that: a session cancelled
    before it ran and a session whose feed is corrupt both present identically,
    as eight cached objects from which no lap parses. Three sessions documented
    as "cancelled; never ran" hold a full set of cache objects, and the 2018
    Italian GP documented as "corrupt" holds the same — so object presence
    separates nothing. The `reason` field is therefore documentation, verified
    here only to the extent that it correctly predicts unavailability.
    """
    fastf1 = pytest.importorskip("fastf1")
    cache = DATA_DIR / "raw" / "fastf1_cache"
    if not cache.exists():
        pytest.skip("cache not present")
    fastf1.Cache.enable_cache(str(cache))
    import warnings

    checked = []
    for entry in _manifest():
        y, r, sid = entry["key"].split("_")
        event = entry["event"].rsplit(" ", 1)[0]
        try:
            sess = fastf1.get_session(int(y), event, sid)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sess.load(laps=True, telemetry=False, weather=False, messages=False)
            n = len(sess.laps)
        except Exception:
            n = 0                      # load or access failed: unavailable, as documented
        assert not n, f"{entry['key']} is documented as unavailable but yields {n} laps"
        checked.append(entry["key"])
    assert checked, "manifest is empty"


def test_no_undocumented_gap_between_cache_and_silver():
    """A cached race absent from silver must be in the manifest."""
    cache = DATA_DIR / "raw" / "fastf1_cache"
    if not cache.exists():
        pytest.skip("cache not present")
    stream_path = SILVER_DIR / "track_status_stream.parquet"
    if not stream_path.exists():
        pytest.skip("event streams not built")
    st = pd.read_parquet(stream_path)
    st = st[st.session_id == "R"]
    documented = {e["key"] for e in _manifest()}
    for (y, r), g in st.groupby(["year", "round"]):
        if bool(g.in_v1_silver.iloc[0]):
            continue
        key = f"{int(y)}_{int(r)}_R"
        assert key in documented or f"{int(y)}_{int(r):02d}_R" in documented, (
            f"{key} is cached and event-level available but missing from silver "
            f"with no manifest entry — an undocumented gap")

"""D-116: stints re-cut at the out-lap where the feed's tyre data lags the stop."""
import numpy as np
import pandas as pd

from pace_f1.data import stint_lag


def _driver(d, pit, change, first="HARD", second="MEDIUM", n=20, feed_from=1):
    rows = []
    for lap in range(1, n + 1):
        known = lap >= feed_from
        stint = (1.0 if lap < change else 2.0) if known else np.nan
        life = (lap - feed_from + 1 if lap < change else lap - change + 1) if known else np.nan
        rows.append({"year": 2025, "round": 6, "session_id": "R", "driver_id": d, "lap_number": lap,
                     "stint_id": stint, "tyre_life": float(life) if known else np.nan,
                     "compound": first if lap < change else second,
                     "pit_in": lap == pit, "pit_out": lap == pit + 1})
    return rows


def _race(lag=True):
    rows = []
    for i, d in enumerate(["AAA", "BBB", "CCC"]):
        pit = 8 + i
        rows += _driver(d, pit, 15 if lag else pit + 1, feed_from=6 if lag else 1)
    rows += _driver("DDD", 4, 5)          # a stop before the feed froze: already right
    return pd.DataFrame(rows)


def test_lagged_race_is_recut_at_the_out_lap():
    laps = _race()
    assert stint_lag.lagged_sessions(laps) == [(2025, 6, "R")]
    fixed, sessions = stint_lag.realign(laps, log=lambda *a: None)
    a = fixed[fixed.driver_id == "AAA"].set_index("lap_number")
    assert a.loc[8, "compound"] == "HARD" and a.loc[9, "compound"] == "MEDIUM"   # pit-in lap 8, out-lap 9
    assert a.loc[1, "tyre_life"] == 1 and a.loc[8, "tyre_life"] == 8               # age from the start
    assert a.loc[9, "tyre_life"] == 1 and a.loc[12, "tyre_life"] == 4               # new set from the out-lap
    assert a.loc[9, "stint_id"] == 2 and a.stint_realigned.all()
    d = fixed[fixed.driver_id == "DDD"]
    assert not d.stint_realigned.any()


def test_idempotent_and_keeps_the_feed():
    fixed, _ = stint_lag.realign(_race(), log=lambda *a: None)
    again, _ = stint_lag.realign(fixed, log=lambda *a: None)
    cols = ["stint_id", "compound", "tyre_life"]
    assert fixed[cols].equals(again[cols])
    assert {"stint_id_feed", "tyre_life_feed", "compound_feed"} <= set(fixed.columns)


def test_clean_race_untouched():
    laps = _race(lag=False)
    assert stint_lag.lagged_sessions(laps) == []
    fixed, sessions = stint_lag.realign(laps, log=lambda *a: None)
    assert sessions == [] and not fixed.stint_realigned.any()
    assert fixed[["stint_id", "compound"]].equals(laps[["stint_id", "compound"]])

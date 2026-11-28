"""The decision map's race-as-it-went inputs and tyre limits (D-120)."""

import pytest

from pace_f1.review import decision_map as M
from pace_f1.sim.inputs import UNOBSERVED_STINT_CAP


def test_madrid_has_one_real_vsc():
    f = M.real_flags(2026, 14)
    assert [k for k, _, _ in f] == ["VSC"]
    kind, on, off = f[0]
    assert 4887 < on < 4888 and off > on


def test_retirements_are_the_lap_after_the_last_completed():
    r = M.real_retirements(2026, 14)
    assert r["STR"] == 14 and r["HAM"] == 7
    assert "NOR" not in r and "ANT" not in r


def test_season_limit_uses_only_earlier_races():
    assert M.season_tyre_limit(2026, 1) == UNOBSERVED_STINT_CAP      # nothing earlier: the pooled floor
    early, late = M.season_tyre_limit(2026, 3), M.season_tyre_limit(2026, 14)
    assert all(late[c] >= UNOBSERVED_STINT_CAP[c] for c in late)
    assert early != late


@pytest.mark.parametrize("q", [0.9, 0.95])
def test_season_limit_rises_with_the_quantile(q):
    lo, hi = M.season_tyre_limit(2026, 14, 0.5), M.season_tyre_limit(2026, 14, q)
    assert all(hi[c] >= lo[c] for c in hi)


def test_later_flags_are_loaded_in_the_green_laps_between():
    assert M.flag_swap_laps(2026, 1) == [14, 15, 16, 20, 21, 22]      # Australia: three VSCs
    assert M.flag_swap_laps(2026, 14) == []                           # Madrid: one


def test_each_world_takes_the_first_flag_not_yet_ended():
    import dataclasses

    import numpy as np

    @dataclasses.dataclass
    class St:
        alive: np.ndarray
        total_time: np.ndarray
        sc_from_s: object = None
        sc_until_s: object = None
        sc_until_vsc: object = None

    flags = [(100.0, 200.0, True), (500.0, 600.0, False)]
    st = St(np.ones((3, 2), bool), np.array([[150.0, 160.0], [250.0, 240.0], [700.0, 710.0]]))
    out = M._load_flag(st, flags)
    assert list(out.sc_from_s) == [100.0, 500.0, 500.0]               # past every flag: keeps the last
    assert list(out.sc_until_vsc) == [True, False, False]

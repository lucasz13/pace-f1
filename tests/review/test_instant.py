"""The instant incident call (D-119): a firm call needs a gain above the noise."""

import numpy as np

from pace_f1.review.instant import CarTable, _spells


def table(box_gain_flag, box_gain_clear=0.0, worlds=512, noise=1.0):
    rng = np.random.default_rng(0)
    stay = rng.normal(10, 2, worlds)
    box_f = stay + box_gain_flag + rng.normal(0, noise, worlds)
    box_n = stay + box_gain_clear + rng.normal(0, noise, worlds)
    return CarTable("NOR", 14, ["box", "stay"], ["stop_now", "wait"], [False, False],
                    np.array([[box_f, stay]] * 3), np.array([box_n, stay]), 0.0)


def test_a_clear_gain_is_a_firm_box():
    assert table(3.0).call(0.8, 0.5)["call"] == "BOX"


def test_a_clear_loss_is_a_firm_stay():
    assert table(-3.0).call(0.8, 0.5)["call"] == "STAY"


def test_a_gain_inside_the_noise_waits():
    assert table(0.05).call(0.5, 0.5)["call"] == "WAIT"


def test_one_option_is_no_choice():
    t = table(1.0)
    one = CarTable("VER", 14, ["box"], ["stop_now"], [False], t.flag[:, :1], t.none[:1], 0.0)
    assert one.call(0.5, 0.5)["call"] == "NO CHOICE"


def test_a_short_dip_is_not_a_spell():
    t = np.arange(0, 10, 0.5)
    on = (t >= 2) & (t < 3)
    assert _spells(t, on, 1.5) == []
    on = (t >= 2) & (t < 5)
    assert _spells(t, on, 1.5) == [(2.0, 4.5, 3.5)]

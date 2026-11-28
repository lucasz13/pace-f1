"""The pit-window brief (D-111): its numbers come from the result, its wording follows them."""

from pace_f1.review.window import WindowResult, brief


def _opt(name, stop, comp, pts, loss, lo, se=0.3, plan=""):
    return {"option": name, "stop_lap": stop, "compound": comp, "plan": plan or name, "points": pts,
            "places": 4.0, "loss_vs_best": loss, "se": se, "worst_model_loss": loss,
            "loss_vs_best_min_over_models": lo, "loss_vs_best_max_over_models": loss, "chance_best": 0.0,
            "points_by_model": {}}


def _result(around, flag=None):
    opts = [_opt("L30_HARD", 30, "HARD", 17.7, 0.0, 0.0), _opt("L31_HARD", 31, "HARD", 17.1, 0.6, 0.5),
            _opt("L32_HARD", 32, "HARD", 16.2, 1.5, 1.4),
            _opt("L32_MEDIUM", 32, "MEDIUM", 15.8, 1.9, 1.7, plan="next stop L32 on MEDIUM (team's plan)")]
    traffic = {"pit_loss_s": 23.0, "place_now": 4, "around": around}
    if flag:
        traffic.update(flag=flag, pit_loss_under_flag_s=13.8, can_reach_pit_entry=True)
    else:
        traffic.update(rejoin_place_if_stop_now=5, places_lost_if_stop_now=1, gap_to_car_behind_on_rejoin_s=0.3)
    reasons = {"traffic": traffic, "current_tyre": {"compound": "MEDIUM", "age": 19},
               "wear_s_per_lap": {"MEDIUM": 0.12, "HARD": 0.1}, "support_laps": {"HARD": 27},
               "stints": [{"option": "L30_HARD", "stint_laps_after_stop": [27]}]}
    return WindowResult(2025, 4, "NOR", 30, opts, ["L30_HARD"], "L30_HARD", reasons, ["a", "b", "c", "d"], 256)


def _car(d, gap, p=0.8, lap=33):
    return {"driver": d, "place": 2, "gap_s": gap, "compound": "MEDIUM", "tyre_age": 16,
            "p_stop_in_window": p, "median_stop_lap": lap}


def test_the_brief_compares_with_the_team_plan_and_states_the_robust_margin():
    b = brief(_result([_car("RUS", -3.5)]), team_option="L32_MEDIUM")
    assert b["decision"] == "Stop on lap 30 for hards."
    assert "1.9 points over stop on lap 32 for mediums (the team's plan)" in b["key_points"][0]
    assert "at least 1.7 in every one of the 4 model versions" in b["key_points"][0]
    assert len(b["key_points"]) <= 4


def test_the_undercut_sentence_follows_where_the_cars_are():
    ahead = " ".join(brief(_result([_car("RUS", -3.5)]))["key_points"])
    behind = " ".join(brief(_result([_car("HAM", 9.6)]))["key_points"])
    assert "chance to undercut them" in ahead and "covers" not in ahead
    assert "covers their undercut" in behind


def test_under_a_safety_car_the_cheap_stop_leads_and_green_traffic_is_not_claimed():
    b = brief(_result([], flag="SC"), team_option="L32_MEDIUM")
    assert b["key_points"][0].startswith("SC out and the car can still reach the pit entry")
    assert not any("rejoins" in s for s in b["key_points"])


def test_a_flag_still_running_means_the_cheap_stop_is_this_lap():
    r = _result([], flag="SC")
    r.reasons["traffic"].update(can_reach_pit_entry=True, flag_out_for_s=95.0)
    first = brief(r, team_option="L32_MEDIUM")["key_points"][0]
    assert first.startswith("SC still out (for 95 s so far): a stop this lap costs about 14 s")
    assert "next lap" not in first


def test_a_window_of_stop_now_or_stay_out_reads_as_a_close_call():
    r = _result([])
    r.options.append(_opt("NO_STOP_IN_WINDOW", None, None, 17.6, 0.1, 0.1))
    r.window[:] = ["L30_HARD", "NO_STOP_IN_WINDOW"]
    assert brief(r)["decision"] == ("Close call: stop on lap 30 or stay out; "
                                    "stop on lap 30 for hards is marginally best.")


def test_one_model_version_reports_the_noise_not_a_model_check():
    r = _result([])
    r.models[:] = ["snapshot"]
    first = brief(r, team_option="L32_MEDIUM")["key_points"][0]
    assert "give or take 0.6 (fast mode: one model version)" in first and "every one" not in first


def test_one_lap_with_two_tyres_about_equal_reads_once():
    r = _result([])
    r.options.append(_opt("L30_MEDIUM", 30, "MEDIUM", 17.6, 0.1, 0.1))
    r.window[:] = ["L30_HARD", "L30_MEDIUM"]
    assert brief(r)["decision"] == "Stop on lap 30; hards or mediums about equal, hards marginally best."


def test_a_rival_with_an_unrecorded_tyre_age_is_still_described():
    car = _car("RUS", -3.5)
    car["tyre_age"] = None
    text = " ".join(brief(_result([car]))["key_points"])
    assert "RUS (P2, -3.5 s, medium) 80% by L33" in text


def test_a_stint_past_the_data_says_the_later_stops_are_uncertain():
    r = _result([])
    r.reasons["stints"] = [{"option": "L30_HARD", "stint_laps_after_stop": [40]}]
    text = " ".join(brief(r)["key_points"])
    assert "runs 40 laps, more than the 27 the tyre data supports" in text

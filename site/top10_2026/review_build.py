"""Build the author's review page for the ten criticised 2026 pit calls.

    python site/top10_2026/review_build.py

Reads artifacts/review/2026_top10/top10.json, the two review cards and the source list in
docs/top10_2026_candidates.md. Writes site/top10_2026/review.html. Answers live in the artifact's
database (collection "reviews", one document per car).
"""

import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("top10_page", HERE / "build.py")
page = importlib.util.module_from_spec(spec)
spec.loader.exec_module(page)

TEAM = {"HAM": "Ferrari", "LEC": "Ferrari", "NOR": "McLaren", "VER": "Red Bull", "RUS": "Mercedes", "ANT": "Mercedes"}
CAR = {"HAM": "Hamilton", "LEC": "Leclerc", "NOR": "Norris", "VER": "Verstappen", "RUS": "Russell", "ANT": "Antonelli"}
VERSION = {
    "snapshot": "Base model", "wear-25": "Tyre wear 25% lower", "wear+25": "Tyre wear 25% higher",
    "prior-wear": "Tyre wear from prior data", "overtake-x0.5": "Overtaking half as easy",
    "overtake-x2": "Overtaking twice as easy", "rivals-react-x3": "Rivals react 3x more",
    "pitloss-2": "Pit stop 2 s cheaper", "pitloss+2": "Pit stop 2 s dearer",
    "vsc-disc-0.7": "VSC stop cost x0.7", "vsc-disc-0.9": "VSC stop cost x0.9",
    "sc-disc-0.45": "SC stop cost x0.45", "sc-disc-0.75": "SC stop cost x0.75",
}

# (rank, driver): headline, PACE's read, the question for the author
TEXT = {
    (1, "HAM"): ("Ferrari pits Hamilton for softs under the late VSC",
                 "The 11 versions that follow Ferrari's plan only compare stopping now with stopping a few laps later, and rate "
                 "them equal. The 11 on a typical plan mostly make no further stop and rate that 0.8 to 3 points better. The grade "
                 "follows the version least critical of the team, so the call stands. A direct test of no further stop beats the "
                 "real stop in all 11 versions, by 0.7 to 3.0 points.",
                 "PACE's live call keeps both options: stop now, or stay out to the finish. "
                 "Would you have trusted the hards for 40 laps when the data supported 35?"),
    (2, "NOR"): ("McLaren keeps Norris out when Antonelli pits",
                 "Low-confidence grade. A stop needed about 31 laps on hards against 27 supported. With the limit widened by 25%, "
                 "no version shows a loss of 1 point (average 0.07), so PACE backs staying out.",
                 "Norris and McLaren both said the stop timing decided the win. Is PACE's view here a miss?"),
    (3, "HAM"): ("Hamilton stays out under the VSC, against the team's view",
                 "20 of 22 versions rate staying out ahead of a stop. The 2 that favour stopping both use tyre wear from prior "
                 "data. In the race Hamilton lost 1.8 to 3.1 s a lap to Leclerc after lap 42 and fell from P3 to P6. "
                 "Hamilton and Ferrari both called it an error.",
                 "Do you read this as a clear PACE miss, caused by a tyre model that assumes steady wear?"),
    (4, "HAM"): ("Ferrari keeps Hamilton out under the first VSC",
                 "Low-confidence grade. A stop meant about 46 laps on hards against 27 supported, and Mercedes did run that stint. "
                 "11 of 22 versions see a loss of at least 1 point from staying out, and the average is 0.97.",
                 "Do you agree the tyre limit was too cautious? Hamilton said at least one Ferrari should have come in."),
    (4, "LEC"): ("Ferrari keeps Leclerc out under the first VSC",
                 "Low-confidence grade on the same long hard stint. 8 of 22 versions see a loss of at least 1 point and the average "
                 "is 0.49. The version least critical of Ferrari favours staying out. Ferrari and Leclerc said they had no regrets.",
                 "PACE leans to stopping Hamilton and keeping Leclerc out. Does that split match your read?"),
    (5, "VER"): ("Red Bull keeps Verstappen out after Russell stops",
                 "17 of 18 versions prefer a stop on lap 44, 15 for hards and 2 for mediums. 14 see a loss of at least 1 point, "
                 "and the average loss is 1.62. In the version least critical of Red Bull, staying out costs nothing, so PACE "
                 "calls this a fair alternative. Red Bull really stopped on lap 49, and he finished P2, 1.6 s behind Russell.",
                 "Verstappen was leading, and stopping on lap 44 would drop him 3 places for a while. "
                 "Would a strategist accept that to cover Russell?"),
    (6, "HAM"): ("Ferrari keeps Hamilton out on old mediums under the VSC",
                 "All 22 versions rate staying out ahead of a stop, by 0.5 to 6 points. Autosport's own model also found that a "
                 "stop would have changed little. This keeps a 50-lap medium stint, the same kind of long run that fooled the "
                 "review in Singapore.",
                 "Can you trust a 50-lap medium stint at Monza, or should this move from agrees to unsure?"),
    (7, "NOR"): ("McLaren pits Norris as the VSC ends",
                 "None of the 22 versions shows a loss of 1 point. Stopping on lap 15 and one lap later are within 1 point either "
                 "way. The real loss came on lap 14. The new incident call saw Stroll slow 1.5 s after it began, about 36 s before Norris's "
                 "last chance to box. It leaned to boxing by 0.1 to 0.2 points, inside the noise, so it made no firm call. "
                 "Knowing the VSC, boxing on lap 14 was worth 3.7 points, and the simulated win chance goes from 42% to 92%.",
                 "PACE saw it in time but did not commit. Should it call box on a small lean when a car has just stopped?"),
    (8, "VER"): ("Red Bull pits Verstappen under the early safety car",
                 "Stopping under the safety car scores 3 to 5 points better than staying out when the race finishes on a typical "
                 "plan. On Red Bull's own plan, stopping a few laps later is about equal.",
                 "Verstappen's regret was about the long stint after this stop. Is the pit call itself the right thing to test?"),
    (9, "RUS"): ("Mercedes keeps Russell out under the VSC",
                 "Low-confidence grade. He had no new sets left, so this assumes his least-worn used sets from the weekend. "
                 "None of the 22 versions shows a loss from staying out.",
                 "Wolff later said two stops was the best option. PACE sees no gain from it. Do you agree?"),
    (10, "ANT"): ("Mercedes keeps Antonelli out after Russell stops",
                  "All 18 versions prefer a stop on lap 44 for his last new hards. 10 see a loss of at least 1 point, and the "
                  "average loss is 1.36. Mercedes really stopped on lap 51, and he finished P3, under 2 s behind Russell.",
                  "The smallest loss, 0.30 points, is under the limit for fine, but most versions see a clear loss, so our rule "
                  "says alternative. Do you accept that label?"),
}

# (rank, driver): the decision map in plain words, written after the run (D-120)
MAPTEXT: dict[tuple[int, str], str] = {
    (1, "HAM"): "With hindsight, the best call was to stay out to the finish, about 0.9 points better than the stop for "
                "softs. 8 of 11 versions agree on the direction, but only 5 see a full point, so it is close. Every stop "
                "from lap 39 on costs points. Live mode now agrees with the critics: with the season tyre limit it says "
                "stay out to the finish on laps 54 to 56. Take care: the simulator gives Ferrari's plan 15 points, and "
                "Hamilton really scored 10.",
    (2, "NOR"): "Lap 26, when Antonelli pitted, is not where the race was lost: stopping then instead of on lap 27 is "
                "worth only +0.4. The big chance was the safety car on lap 6. A stop then for hards, as Verstappen made, "
                "is worth +5.3 points in all 11 versions and lifts the simulated win chance from 31% to 90%. Live mode "
                "missed it: under the safety car it said stay out and stop on lap 15, because 51 laps on hards is over the "
                "season tyre limit at round 4 (46 laps). Verstappen really ran 51 laps on those hards.",
    (3, "HAM"): "The map does not match this race, so do not trust it here. It rates Hamilton's real plan (44 laps on "
                "softs) best and the VSC stop for mediums 1.6 points worse. But it gives the real plan 14.5 points, and "
                "Hamilton really scored 8. In the real race Leclerc, who stopped, gained 43 s on Hamilton from lap 38 to "
                "the finish. The tyre model gives every car the same straight-line wear on each tyre, so it cannot show "
                "Hamilton's softs fading. Live mode said stop now for mediums on lap 39, as the critics and Ferrari did.",
    (4, "HAM"): "With hindsight, stopping under the first VSC on lap 12 for hards was best by a clear margin: +5.8 points "
                "in all 11 versions. The simulator fits this race well (13 points for the real plan, 12 really scored). "
                "Live mode missed it for Hamilton: under the VSC it said stay out and stop on lap 16. Round 1 has no "
                "earlier 2026 races, so the live tyre limit falls back to the cautious pre-season one.",
    (4, "LEC"): "Same as Hamilton: stopping under the first VSC on lap 12 for hards was best, +5.5 points in all 11 "
                "versions. The simulator fits well (14.5 points for the real plan, 15 really scored). Live mode got this "
                "one: on lap 12 under the VSC it said stop now for hards. Ferrari's 'no regrets' does not hold up here.",
    (5, "VER"): "With hindsight, the best stop was around laps 38 to 41 for hards: +3.9 points at lap 40, in all 11 "
                "versions, and the simulated win chance goes from 6% to 59%. Stopping on lap 44 to cover Russell is "
                "still worth +1.2. Waiting until lap 49, as Red Bull did, was the weakest of these. The simulator fits "
                "well (17.9 points against 18). Live mode said stop now on lap 40, and again on laps 43 and 44.",
    (6, "HAM"): "The map says the extra stop under the VSC on lap 28 costs 8.4 points, and every extra stop costs at "
                "least 4. Treat this with care, because the real race points the other way: Antonelli stopped under the "
                "VSC, lost 13.8 s doing it, then gained 30 s on Hamilton by the finish. Two inputs are likely too harsh "
                "here: a VSC stop is charged 80% of a normal stop (Antonelli's cost about half), and straight-line wear "
                "undercounts old mediums. Live mode said stop now for hards on lap 28, as the critics did.",
    (7, "NOR"): "With wear fitted on the whole race, the answer is the same as before and stronger: box on lap 14 for "
                "hards, +6.6 points in all 11 versions, win chance 17% to 100% in the simulator. Lap 15, the stop McLaren "
                "made, was the best choice left once lap 14 was missed. Live mode at the end of lap 13 could not know "
                "Stroll would stop; the instant incident call gave a firm BOX 5.5 s before the last chance. The simulator "
                "is kinder to McLaren's real plan than the race was (18.4 points against 15).",
    (8, "VER"): "Red Bull got this right. Stopping under the early safety car on lap 6 beats every other choice by at "
                "least 3.3 points, in all 11 versions. The simulator fits well (10.8 points against 10). Live mode did "
                "not see it: under the safety car it said stay out and stop on lap 15, because 51 laps on hards is over "
                "the season tyre limit (46 laps). Verstappen ran exactly that stint.",
    (9, "RUS"): "Low confidence: he had no new sets left, so this assumes his least-worn used sets from the weekend "
                "(medium 5 laps, hard 20). The map says any extra stop costs 12 to 23 points, and live mode said stay out "
                "to the finish on laps 26 to 28. The simulator matches his real result (18 points). But the same Monza "
                "doubt as Hamilton applies: Antonelli stopped under the VSC and finished 3.9 s ahead of Russell, after "
                "running 0.6 s behind him before it. A stop costs 28.8 s here in the model, and a VSC stop 80% of that, "
                "which looks too dear.",
    (10, "ANT"): "With hindsight, the best was lap 52, under the late VSC: +4.9 points. Nobody could see that VSC coming "
                 "on lap 51, so that part is luck. Without it, the best was a stop around laps 39 to 41 (+2.7 at lap 40). "
                 "Lap 44, covering Russell, is worth +1.7, and all 11 versions see a gain. The simulator fits well (15.4 "
                 "points against 15). Live mode said stop now on lap 42 and on laps 49 to 51.",
}

EXTRA_SOURCES = {
    9: [("Speedweek / Wolff", page.SRC["rus"]),
        ("RacingNews365 / Russell", "https://racingnews365.com/george-russell-voices-mercedes-surprise-over-decisive-kimi-antonelli-pit-stop-call")],
    10: [("Speedweek", page.SRC["ant"])],
}


def sources() -> dict[int, list[tuple[str, str]]]:
    text = (ROOT / "docs" / "top10_2026_candidates.md").read_text(encoding="utf-8")
    block = text.split("## Sources (pages opened)")[1].split("## Notes for reading")[0]
    out = dict(EXTRA_SOURCES)
    for line in block.splitlines():
        m = re.match(r"(\d+)\. ", line)
        if m:  # F1 Oversteer criticised the start tyre and was removed from the Singapore count
            out[int(m[1])] = [(n, u) for n, u in re.findall(r"\[([^\]]+)\]\((https?://[^)]+)\)", line)
                              if "F1 Oversteer" not in n]
    return out


def versions(arms: list[dict]) -> list[dict]:
    rows: dict[str, dict] = {}
    for a in arms:
        table = json.loads(a["table"]) if isinstance(a["table"], str) else a["table"]
        real = next(r for r in table if r.get("is_real"))
        gap = real["points"] - max(r["points"] for r in table if not r.get("is_real"))
        rows.setdefault(a["model"], {"name": VERSION[a["model"]]})[a["continuation"]] = {
            "gap": round(gap, 2), "loss": round(a["loss_points"], 2)}
    return list(rows.values())


MAPS = ROOT / "artifacts" / "review" / "2026_top10"
TYRE = {"SOFT": "softs", "MEDIUM": "mediums", "HARD": "hards"}


def _plan_text(stops: list) -> str:
    if not stops:
        return "No further stop"
    return ", then ".join(f"stop lap {s} for {TYRE[c]}" for s, c in stops).capitalize()


def _label_text(label: str) -> str:
    """'L14 hard, L43 soft' -> 'Stop lap 14 for hards, then stop lap 43 for softs'."""
    if label == "no further stop":
        return "No further stop"
    return _plan_text([(int(p.split()[0][1:]), p.split()[1].upper()) for p in label.split(", ")])


def _fits(call: dict | None, lap: int, best: dict) -> bool:
    """A live call fits the best decision when its next stop is on that lap or one lap before, on the same tyre."""
    if not call:
        return False
    nxt = [x for x in call["stops"] if x[0] >= lap - 1]
    if not best["stops"]:
        return not nxt
    s, c = best["stops"][0]
    return bool(nxt) and 0 <= s - nxt[0][0] <= 1 and nxt[0][1] == c


def _real_stops(rnd: int, driver: str) -> list[list]:
    """The car's real stops as [lap, compound fitted]."""
    import pandas as pd

    from pace_f1.settings import SILVER_DIR

    st = pd.read_parquet(SILVER_DIR / "stints.parquet")
    st = st[(st.year == 2026) & (st["round"] == rnd) & (st.session_id == "R") & (st.driver_id == driver)].sort_values("start_lap")
    rows = list(st.itertuples())
    return [[int(a.end_lap), str(b.compound)] for a, b in zip(rows, rows[1:])]


# the simulator and the real race disagree here (see each case's text)
DOUBT = {(17, "HAM"), (13, "HAM"), (13, "RUS")}


def decision_map(rnd: int, driver: str) -> dict | None:
    """The D-120 map for one car: best decision with hindsight, model versions, live calls lap by lap."""
    f = MAPS / f"map_{rnd}_{driver}_hindsight.json"
    if not f.exists():
        return None
    h = json.loads(f.read_text(encoding="utf-8"))
    b = h["best"]
    base = next(x for x in h["team_baselines"] if x["from_lap"] == b["from_lap"])
    # the decision to match: the best option if it beats the team's plan, else the team's own plan
    target = b if b["gain"] > 0 else {"stops": [x for x in _real_stops(rnd, driver) if x[0] >= int(b["from_lap"]) - 1]}
    g = [{"name": VERSION.get(v["model"], v["model"]), "gain": round(v["gain"], 2)} for v in h.get("versions", [])]
    lv = MAPS / f"map_{rnd}_{driver}_live.json"
    live, limit_live = [], None
    if lv.exists():
        lvj = json.loads(lv.read_text(encoding="utf-8"))
        limit_live = lvj["limit"]
        for s in lvj["laps"]:
            live.append({"lap": s["lap"], "flag": s["flag"], "main": s["main"]["call"] if s["main"] else None,
                         "second": s["second"]["call"] if s.get("second") else None, "gap": s.get("second_vs_main"),
                         "fits": _fits(s["main"], s["lap"], target), "fits2": _fits(s.get("second"), s["lap"], target)})
    inst = MAPS / f"map_{rnd}_{driver}_instant.json"
    instant = None
    if inst.exists():
        x = json.loads(inst.read_text(encoding="utf-8"))
        ff = x["first_firm"]
        instant = {"lap": x["lap"], "alert": round(x["alert_s"] - x["onset_s"], 1),
                   "firm": None if not ff else {"t": ff["since_onset_s"], "call": ff["call"], "gain": ff["gain"],
                                                "se": ff["se"], "m": ff["m_to_commit"]},
                   "last": round(x["last"]["since_onset_s"], 1), "ms": round(x["decide_ms_median"])}
    return {
        "best": {"plan": _plan_text(b["stops"]), "lap": int(b["first_stop"]), "gain": round(b["gain"], 2),
                 "se": round(b["se"], 2), "win": round(b["win"], 2), "team_win": round(base["team_win"], 2),
                 "team_points": round(base["team_points"], 1), "points": round(b["points"], 1)},
        "real_stop": h.get("case_stop", h.get("stop_lap")), "case_lap": h.get("case_lap"),
        "real_points": h.get("real_points"), "fit": h.get("fit", "lap"), "doubt": (rnd, driver) in DOUBT,
        "team_best": b["gain"] <= 0,
        "by_lap": [{"lap": int(x["first_stop"]), "plan": _label_text(x["plan"]), "gain": round(x["gain"], 2),
                    "se": round(x["se"], 2)} for x in h["best_by_stop_lap"]],
        "versions": g, "over1": sum(v["gain"] >= 1 for v in g), "pos": sum(v["gain"] > 0 for v in g),
        "lo": min((v["gain"] for v in g), default=None), "hi": max((v["gain"] for v in g), default=None),
        "gap": h.get("real_gap"), "limit": h["limit"], "limit_live": limit_live, "live": live, "instant": instant,
    }


def review_card(driver: str) -> dict:
    c = page.card(driver)
    return {k: c.get(k) for k in ("headline", "situation", "why", "context", "expert_note")}


def build() -> list[dict]:
    done = json.loads((ROOT / "artifacts" / "review" / "2026_top10" / "top10.json").read_text(encoding="utf-8"))
    rows = {(r[0], r[3]): r for r in page.ROWS}
    links = sources()
    shorts = page.shortlists()
    out = []
    low = {(r["rank"], r["driver"]): r for r in json.loads((ROOT / "artifacts" / "review" / "2026_top10" /
                                                            "low_confidence.json").read_text(encoding="utf-8"))}
    for c in done:
        has_card = c["label"] == "disagrees"
        c = {**c, **low.get((c["rank"], c["driver"]), {})}
        d, rank = c["driver"], c["rank"]
        r = rows[(rank, CAR[d])]
        title, read, check = TEXT[(rank, d)]
        s = shorts[(rank, d)]
        arms = c.get("arms") or []
        out.append({
            "id": f"{c['race'].lower()}-{d.lower()}", "rank": rank, "race": c["race"], "round": c["round"],
            "lap": c["lap_used"], "car": CAR[d], "team": TEAM[d], "title": title, "call": r[4], "quote": r[5], "who": r[6],
            "src": page.SRC[r[7]], "chip": list(r[8]), "grade": c["grade"], "read": read, "check": check,
            "short": {"main": s["main"], "second": s["second"], "far": s["far_past_data"],
                      "gap": s.get("second_vs_main"), "gap_wear": s.get("second_vs_main_faster_wear")},
            "why": c.get("why"),
            "stats": None if not arms else {"n": c["versions"], "over1": c["versions_losing_1pt"],
                                            "mean": c["mean_loss_points"], "min": c["robust_loss_points"]},
            "versions": versions(arms) if arms else [],
            "sources": [{"n": n, "u": u} for n, u in links.get(rank, [])],
            "card": review_card(d) if has_card else None,
            "map": decision_map(c["round"], d), "mtext": MAPTEXT.get((rank, d)),
        })
    return out


CSS = r"""
/* A pit-wall review desk: call list, evidence, and the author's verdict side by side. */
:root{--bg:#f3f5f8;--panel:#fff;--fg:#14181f;--muted:#5a6473;--line:#d9dee6;--accent:#b85500;--papaya:#ff8000;
--team:#1b6fb3;--other:#b85500;--ask:#fff3e6;
--ok:#1b7a54;--ok-bg:#dff3ea;--dis:#8f4300;--dis-bg:#ffe8d2;--miss:#b3161f;--miss-bg:#fde3e4;--none:#4c5665;--none-bg:#e7eaef;
--display:'Barlow Condensed','Arial Narrow',sans-serif;--body:'Inter',system-ui,sans-serif;--mono:'JetBrains Mono',ui-monospace,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0f1319;--panel:#181d25;--fg:#eef1f5;--muted:#9aa5b4;--line:#2b3340;--accent:#ff9a3d;
--team:#3d8ccb;--other:#d4701c;--ask:#2c2115;
--ok:#6fdcae;--ok-bg:#12352a;--dis:#ffb873;--dis-bg:#40270f;--miss:#ff8d92;--miss-bg:#431a1e;--none:#b4becb;--none-bg:#2a313c;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#0f1319;--panel:#181d25;--fg:#eef1f5;--muted:#9aa5b4;--line:#2b3340;--accent:#ff9a3d;
--team:#3d8ccb;--other:#d4701c;--ask:#2c2115;
--ok:#6fdcae;--ok-bg:#12352a;--dis:#ffb873;--dis-bg:#40270f;--miss:#ff8d92;--miss-bg:#431a1e;--none:#b4becb;--none-bg:#2a313c;color-scheme:dark}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--fg);font:15px/1.55 var(--body);padding-block:28px 56px;
padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
.page{max-width:1360px;margin:0 auto;display:grid;gap:20px}
a{color:inherit;text-decoration-color:var(--papaya);text-underline-offset:3px}
:is(a,button,summary,textarea):focus-visible,.opt input:focus-visible+span{outline:2px solid var(--papaya);outline-offset:2px}
h1,h2{font-family:var(--display);line-height:1.08;text-wrap:balance;margin:0;font-weight:700}
h1{font-size:clamp(32px,4vw,44px)}h2{font-size:clamp(27px,3vw,34px)}
h3{font:500 11px var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:0}
p{margin:0}
.top{display:flex;flex-wrap:wrap;gap:14px 28px;align-items:end;justify-content:space-between;border-bottom:2px solid var(--fg);padding-bottom:14px}
.top>div{min-width:0}.eyebrow{font:500 12px var(--mono);letter-spacing:.06em;color:var(--accent);text-transform:uppercase;margin-bottom:6px}
.lead{color:var(--muted);margin-top:6px;max-width:62ch}
.prog{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
.count{font:700 26px/1 var(--display)}.count small{font:400 13px var(--body);color:var(--muted);margin-left:4px}
.bar{width:150px;height:6px;background:var(--line)}.bar i{display:block;height:100%;background:var(--papaya);width:0}
button{font:600 13.5px var(--body);color:var(--fg);background:var(--panel);border:1px solid var(--line);padding:7px 12px;cursor:pointer}
button:hover{border-color:var(--fg)}
.desk{display:grid;grid-template-columns:220px minmax(0,1fr) 296px;gap:20px;align-items:start}
.rail{display:grid;background:var(--panel);border:1px solid var(--line);position:sticky;top:calc(env(safe-area-inset-top,0px) + 12px)}
.rail button{display:grid;grid-template-columns:24px minmax(0,1fr) 16px;gap:2px 6px;text-align:left;border:0;border-bottom:1px solid var(--line);padding:8px 10px;background:transparent;font-weight:500}
.rail button:last-child{border-bottom:0}.rail button:hover{background:var(--bg)}
.rail button[aria-current="true"]{background:var(--fg);color:var(--bg)}
.rail .n{font:500 12px/20px var(--mono);opacity:.7}.rail .t{font-weight:600;font-size:13.5px;line-height:20px}
.rail .s{grid-column:2/4;font-size:12px;opacity:.75}.rail .d{font-size:13px;line-height:20px;text-align:right}
.case{display:grid;gap:16px;min-width:0}
.block{background:var(--panel);border:1px solid var(--line);padding:18px;display:grid;gap:12px;min-width:0}
.head{display:grid;gap:8px}.meta{font:500 12px var(--mono);color:var(--muted);letter-spacing:.03em}
.facts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px 22px}
.facts>div{min-width:0;display:grid;gap:3px;align-content:start}.quote a{text-decoration-thickness:1px}.sub{font-size:12.5px;color:var(--muted);display:block}
.chip{display:inline-block;font-size:12.5px;font-weight:600;padding:2px 8px;white-space:nowrap;justify-self:start}
.agree{color:var(--ok);background:var(--ok-bg)}.dis{color:var(--dis);background:var(--dis-bg)}.miss{color:var(--miss);background:var(--miss-bg)}.none{color:var(--none);background:var(--none-bg)}
.ask{background:var(--ask);border:1px solid var(--line);padding:14px 16px;display:grid;gap:4px}.ask h3{color:var(--accent)}.ask p{font-weight:500}
.stats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));border-block:1px solid var(--line)}
.stats div{padding:9px 12px 9px 0}.stats div+div{border-left:1px solid var(--line);padding-left:12px}
.stats b{display:block;font:700 25px/1.1 var(--display);font-variant-numeric:tabular-nums}.stats span{font-size:12.5px;color:var(--muted)}
.chart{position:relative;display:grid;gap:4px}
.sides{display:grid;grid-template-columns:96px minmax(0,1fr);font-size:12.5px;color:var(--muted)}
.sides>div{grid-column:2;display:flex;justify-content:space-between;gap:10px}
.sides i{display:inline-block;width:9px;height:9px;margin-right:5px}
.row{display:grid;grid-template-columns:96px minmax(0,1fr);align-items:center}
.row b{font-size:12.5px;font-weight:500}
.track{position:relative;height:34px;background:linear-gradient(var(--line),var(--line)) center/100% 1px no-repeat;touch-action:pan-y}
.grid{position:absolute;top:0;bottom:0;width:1px;background:var(--line)}.grid.zero{background:var(--fg);width:2px}
.tick{position:absolute;top:7px;bottom:7px;width:3px;margin-left:-1.5px;border-radius:2px;box-shadow:0 0 0 1px var(--panel)}
.tick.t{background:var(--team)}.tick.o{background:var(--other)}.tick.on{top:2px;bottom:2px;width:5px;margin-left:-2.5px;z-index:2}
.axis{position:relative;height:18px;margin-left:96px;font:500 11px var(--mono);color:var(--muted)}
.axis span{position:absolute;transform:translateX(-50%)}
.tip{position:absolute;z-index:5;background:var(--fg);color:var(--bg);font-size:12.5px;padding:6px 9px;pointer-events:none;white-space:nowrap;transform:translate(-50%,-100%)}
.note{font-size:12.5px;color:var(--muted)}
.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:520px;font-size:13px;font-variant-numeric:tabular-nums}
th{font:500 11px var(--mono);color:var(--muted);text-align:right;padding:6px 8px;border-bottom:1px solid var(--fg)}th:first-child,td:first-child{text-align:left}
td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right}
details>summary{cursor:pointer;font-weight:600;font-size:14px;color:var(--accent)}details[open]>summary{margin-bottom:10px}
.card{display:grid;gap:10px;font-size:14px}.card h3{margin-bottom:-6px}
.links{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13.5px}
.form{position:sticky;top:calc(env(safe-area-inset-top,0px) + 12px);background:var(--panel);border:1px solid var(--fg);padding:16px;display:grid;gap:14px;min-width:0}
fieldset{border:0;padding:0;margin:0;display:grid;gap:6px;min-width:0}legend{font-weight:600;font-size:13.5px;padding:0;margin-bottom:6px}
.opts{display:flex;flex-wrap:wrap;gap:5px}.opt{cursor:pointer}.opt input{position:absolute;opacity:0;width:1px;height:1px}
.opt span{display:block;font-size:13px;font-weight:500;padding:5px 9px;border:1px solid var(--line)}.opt:hover span{border-color:var(--fg)}
.opt input:checked+span{background:var(--fg);color:var(--bg);border-color:var(--fg)}
label.lbl{font-weight:600;font-size:13.5px;display:grid;gap:6px}
textarea{width:100%;min-height:96px;resize:vertical;font:14px/1.45 var(--body);color:var(--fg);background:var(--bg);border:1px solid var(--line);padding:8px}
.status{font-size:12.5px;color:var(--muted);min-height:18px}.nav{display:grid;grid-template-columns:1fr 1fr;gap:8px}
#fallback{width:100%;min-height:120px;font:12px/1.4 var(--mono)}
footer{font-size:12.5px;color:var(--muted);max-width:90ch}
.mchart{position:relative}.mchart svg{width:100%;height:auto;display:block;overflow:visible}
.mbar.o{fill:var(--other)}.mbar.t{fill:var(--team)}.mbar.best{stroke:var(--fg);stroke-width:1.5}.mbar.on{opacity:.75}
.mchart .gl{stroke:var(--line);stroke-width:1}.mchart .zero{stroke:var(--fg);stroke-width:1.5}
.mchart .ax{font:500 11px var(--mono);fill:var(--muted)}.mchart .mlab{font:500 11px var(--mono);fill:var(--fg)}
.mchart .crit{stroke:var(--fg);stroke-width:1.5;stroke-dasharray:4 3}.mchart .real{stroke:var(--muted);stroke-width:1.5}
.warn{font-size:13px;color:var(--miss);background:var(--miss-bg);padding:8px 10px}
table.live td{text-align:left;vertical-align:top}table.live th{text-align:left}table.live tr.crit td{background:var(--ask)}td.fit{font-weight:600}
@media (max-width:1140px){.desk{grid-template-columns:200px minmax(0,1fr)}.form{grid-column:2;position:static}}
@media (max-width:760px){.desk{grid-template-columns:minmax(0,1fr)}.form{grid-column:1}
.rail{position:static;display:flex;overflow-x:auto}.rail button{flex:0 0 136px;border-bottom:0;border-right:1px solid var(--line)}
.facts{grid-template-columns:minmax(0,1fr)}.sides,.row{grid-template-columns:minmax(0,1fr)}.sides>div{grid-column:1}.axis{margin-left:0}
.stats b{font-size:22px}.sides>div{font-size:11.5px}}
"""

JS = r"""
const DATA = /*DATA*/;
const QS = [
  {k:'team_view', label:"The team's call was", opts:[['good','Good call'],['alternative','Fair alternative'],['mistake','Mistake'],['unsure',"Can't tell"]]},
  {k:'map_view', label:"PACE's new best decision is", opts:[['right','Right'],['partly','Partly right'],['wrong','Wrong'],['unsure',"Can't tell"]]},
  {k:'pace_view', label:"The old full review's read was", opts:[['right','Right'],['partly','Partly right'],['wrong','Wrong'],['unsure',"Can't tell"]]},
  {k:'post', label:'Use in the post', opts:[['yes','Yes'],['maybe','Maybe'],['no','No']]},
];
const KEY = 'pace-ten-review-v1', DOMAIN = [-5, 7], AXIS = [-4, -2, 0, 2, 4, 6];
const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = v => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(2);
const pct = v => ((v - DOMAIN[0]) / (DOMAIN[1] - DOMAIN[0]) * 100).toFixed(2) + '%';
const byId = Object.fromEntries(DATA.map(c => [c.id, c]));
let answers = {}, current = DATA[0].id, db = null, noteTimer = null;
const writing = {}, again = {}, dirty = {};
try { answers = JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch (e) { answers = {}; }

const done = id => !!(answers[id]?.team_view && answers[id]?.map_view);
const setStatus = t => { $('#status').textContent = t; };

function rail() {
  $('#rail').innerHTML = DATA.map(c => `<button type="button" data-id="${c.id}" aria-current="${c.id === current}">
    <span class="n">${c.rank}</span><span class="t">${esc(c.race)}</span><span class="d" aria-label="${done(c.id) ? 'Reviewed' : 'Not reviewed'}">${done(c.id) ? '✓' : '○'}</span>
    <span class="s">L${c.lap} · ${esc(c.car)} · ${esc(verdict(c)[1])}</span></button>`).join('');
  const n = DATA.filter(c => done(c.id)).length;
  $('#count').innerHTML = `${n} of ${DATA.length}<small>cars reviewed</small>`;
  $('#bar').style.width = (n / DATA.length * 100) + '%';
}

function chart(c) {
  const row = (key, name) => `<div class="row"><b>${name}</b><div class="track" data-key="${key}">
    ${AXIS.map(v => `<span class="grid${v === 0 ? ' zero' : ''}" style="left:${pct(v)}"></span>`).join('')}
    ${c.versions.map((v, i) => `<span class="tick ${v[key].gap < 0 ? 'o' : 't'}" data-i="${i}" style="left:${pct(v[key].gap)}"></span>`).join('')}
  </div></div>`;
  return `<div class="chart" id="chart" role="img" aria-label="Points gap between the team's call and the best other option for each model version. The table below lists every value.">
    <div class="sides"><div><span><i style="background:var(--other)"></i>Another option scores more</span><span>Team's call scores more<i style="background:var(--team);margin:0 0 0 5px"></i></span></div></div>
    ${row('own', "Team's plan")}${row('typ', 'Typical plan')}
    <div class="axis">${AXIS.map(v => `<span style="left:${pct(v)}">${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v)}</span>`).join('')}</div>
    <div class="tip" id="tip" hidden></div>
  </div>
  <p class="note">Each mark is one model version. The axis is the points gap between the team's call and the best other option. The grade uses its own loss figure, shown in the table.</p>
  <details><summary>See all ${c.stats.n} versions</summary><div class="wrap"><table>
    <thead><tr><th>Version</th><th>Team's plan: gap</th><th>loss</th><th>Typical plan: gap</th><th>loss</th></tr></thead>
    <tbody>${c.versions.map(v => `<tr><td>${esc(v.name)}</td><td>${fmt(v.own.gap)}</td><td>${fmt(v.own.loss)}</td><td>${fmt(v.typ.gap)}</td><td>${fmt(v.typ.loss)}</td></tr>`).join('')}</tbody>
  </table></div></details>`;
}

function evidence(c) {
  if (!c.stats) return `<section class="block"><h3>Model evidence</h3>
    <p>PACE compared no options here. Reason given: ${esc(c.why)}.</p></section>`;
  const s = c.stats;
  return `<section class="block"><h3>How the model versions scored it</h3>
    <div class="stats"><div><b>${s.over1} of ${s.n}</b><span>versions lose 1+ point</span></div>
    <div><b>${fmt(s.mean)}</b><span>average loss, points</span></div>
    <div><b>${fmt(s.min)}</b><span>smallest loss, points</span></div></div>
    ${chart(c)}</section>`;
}

function reviewCard(c) {
  if (!c.card) return '';
  const k = c.card;
  return `<section class="block"><details><summary>Read the review card</summary><div class="card">
    <p><b>${esc(k.headline)}</b></p>
    <h3>Situation</h3><p>${esc(k.situation)}</p><h3>Why</h3><p>${esc(k.why)}</p>
    ${k.context ? `<h3>After the race</h3><p>${esc(k.context)}</p>` : ''}
    ${k.expert_note ? `<h3>Note for the expert</h3><p>${esc(k.expert_note)}</p>` : ''}
  </div></details></section>`;
}

function liveCall(s) {
  const risk = o => o.past_data.map(p => `the ${p.tyre} runs ${p.laps} laps, data supports ${p.supported}`).join('; ');
  const one = v => (v > 0 ? '+' : '−') + Math.abs(v).toFixed(1);
  const m = s.main, x = s.second, eq = m.about_equal_laps;
  let out = `<span><b>${esc(m.call)}</b></span>`;
  if (eq.length) out += `<span class="sub">Laps ${eq[0]} to ${eq[1]} score about the same.</span>`;
  if (m.past_data.length) out += `<span class="sub">${s.far ? 'Far past the tyre data' : 'Thin tyre data'}: ${esc(risk(m))}.</span>`;
  if (x) {
    out += `<span style="margin-top:6px"><b>Or: ${esc(x.call.toLowerCase())}</b></span>
      <span class="sub">${one(s.gap)} points against the main call${s.gap_wear == null ? '' : `, ${one(s.gap_wear)} if tyres wear 25% faster`}.</span>`;
    if (x.past_data.length) out += `<span class="sub">Thin tyre data: ${esc(risk(x))}. The strategist must judge the tyre.</span>`;
  }
  return out;
}

const one = v => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(1);
const pc = v => Math.round(v * 100) + '%';
const NAME = {ANT: 'Antonelli', RUS: 'Russell', LEC: 'Leclerc', VER: 'Verstappen', NOR: 'Norris', HAM: 'Hamilton'};

function verdict(c) {
  const m = c.map;
  if (!m) return ['none', 'Map not run'];
  const g = m.best.gain;
  if (m.doubt) return ['none', 'Map doubtful: simulator and race disagree'];
  if (g <= 0) return ['agree', "Team's plan was the best"];
  if (g < 1) return ['agree', 'Team within 1 pt of the best'];
  if (m.lo >= 1) return ['miss', `Missed ${one(g)} pts, every version`];
  return ['dis', `Missed ${one(g)} pts, ${m.over1} of ${m.versions.length} versions`];
}

function mapChart(c) {
  const m = c.map, rows = m.by_lap.filter(r => r.lap > 0), none = m.by_lap.find(r => r.lap === 0);
  const all = rows.concat(none ? [none] : []);
  const W = 760, H = 230, L = 40, R = 8, T = 14, B = 34, n = all.length + (none ? 1 : 0);
  const lo = Math.min(-1, ...all.map(r => r.gain)), hi = Math.max(1, ...all.map(r => r.gain));
  const step = (hi - lo) > 8 ? 2 : 1, yt = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) yt.push(v);
  const y = v => T + (hi - v) / (hi - lo) * (H - T - B), bw = (W - L - R) / n;
  const x = i => L + i * bw;
  const idx = r => r.lap === 0 ? n - 1 : rows.indexOf(r);
  const bar = r => {
    const i = idx(r), top = y(Math.max(0, r.gain)), h = Math.max(1, Math.abs(y(r.gain) - y(0)));
    const best = !m.team_best && r.lap === m.best.lap;
    return `<rect class="mbar ${r.gain > 0 ? 'o' : 't'}${best ? ' best' : ''}" data-i="${all.indexOf(r)}" x="${(x(i) + 1).toFixed(1)}" y="${top.toFixed(1)}" width="${Math.max(1, bw - 2).toFixed(1)}" height="${h.toFixed(1)}" rx="${Math.min(3, bw / 4).toFixed(1)}"></rect>`;
  };
  const mark = (lap, cls, text, dy) => {
    let i = rows.findIndex(r => r.lap === lap), cx;
    if (i >= 0) cx = x(i) + bw / 2;
    else {                                     // no bar on the team's own lap: mark the gap where it would be
      i = rows.findIndex(r => r.lap > lap);
      if (i <= 0) return '';
      cx = x(i);
    }
    const right = cx < W - 110;
    return `<line class="${cls}" x1="${cx}" x2="${cx}" y1="${T - 6}" y2="${H - B}"></line><text class="mlab" x="${right ? cx + 4 : cx - 4}" y="${T + 2 + dy}" text-anchor="${right ? 'start' : 'end'}">${text}</text>`;
  };
  const xt = rows.filter(r => r.lap % 5 === 0).map(r => `<text class="ax" x="${x(rows.indexOf(r)) + bw / 2}" y="${H - B + 15}" text-anchor="middle">${r.lap}</text>`).join('');
  return `<div class="mchart" id="mchart">
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Points gained over the team's real plan, by the lap of the next stop. The table below lists every value.">
      ${yt.map(v => `<line class="${v === 0 ? 'zero' : 'gl'}" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"></line><text class="ax" x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v)}</text>`).join('')}
      ${all.map(bar).join('')}
      ${mark(c.lap, 'crit', 'criticised', 0)}
      ${m.real_stop && m.real_stop !== c.lap ? mark(m.real_stop, 'real', 'team stopped', 14) : ''}
      ${xt}${none ? `<text class="ax" x="${x(n - 1) + bw / 2}" y="${H - B + 15}" text-anchor="middle">none</text>` : ''}
      <text class="ax" x="${(L + W - R) / 2}" y="${H - 3}" text-anchor="middle">lap of the next stop</text>
    </svg><div class="tip" id="mtip" hidden></div></div>
    <div class="sides" style="grid-template-columns:0 minmax(0,1fr)"><div><span><i style="background:var(--other)"></i>Scores more than the team's plan</span><span>Scores less<i style="background:var(--team);margin:0 0 0 5px"></i></span></div></div>
    <p class="note">Each bar is the best plan whose next stop comes on that lap, valued against the team's real plan in the same simulated races. With hindsight: the real safety cars and VSCs, the real retirements, every rival on its real plan. "none" is no further stop. The outlined bar is the best, when it beats the team.</p>`;
}

function mapSection(c) {
  const m = c.map;
  if (!m) return `<section class="block"><h3>Best decision and when</h3><p>Not run yet.</p></section>`;
  const b = m.best, v = verdict(c), lapTxt = m.team_best ? "Team's plan" : b.lap ? `Lap ${b.lap}` : 'No stop';
  let gap = '';
  if (m.gap) {
    const g = m.gap, side = t => t >= 0 ? `${t.toFixed(1)} s ahead of` : `${(-t).toFixed(1)} s behind`;
    gap = `<p class="note"><b>Real race, no simulator.</b> ${esc(c.car)} was ${side(g.gap_before_s)} ${NAME[g.rival] || g.rival} after lap ${g.laps[0]}, ${side(g.gap_after_stops_s)} after lap ${g.laps[1]}, and finished ${side(g.gap_at_finish_s)}. Net, ${esc(c.car)} ${g.gap_at_finish_s - g.gap_before_s >= 0 ? 'gained' : 'lost'} ${Math.abs(g.gap_at_finish_s - g.gap_before_s).toFixed(1)} s to ${NAME[g.rival] || g.rival} from lap ${g.laps[0]} to the finish.</p>`;
  }
  const live = !m.live.length ? '' : `<h3 style="margin-top:6px">Could PACE see it live? Only what was known at the end of the lap before</h3>
    <div class="wrap"><table class="live"><thead><tr><th>Lap</th><th>Flag</th><th>PACE's live call</th><th>Other call</th></tr></thead><tbody>
    ${m.live.map(r => `<tr${r.lap === c.lap ? ' class="crit"' : ''}><td>${r.lap}${r.lap === c.lap ? ' ◆' : ''}</td><td>${r.flag || ''}</td>
      <td class="${r.fits ? 'fit' : ''}">${r.fits ? '✓ ' : ''}${esc(r.main || '-')}</td>
      <td class="${r.fits2 ? 'fit' : ''}">${r.second ? `${r.fits2 ? '✓ ' : ''}${esc(r.second)} <span class="sub">${one(r.gap)} pts</span>` : '-'}</td></tr>`).join('')}
    </tbody></table></div>
    <p class="note">✓ marks a call that matches the best decision${m.team_best ? ", here the team's own plan" : ''} (next stop on that lap or one lap before, same tyre). ◆ is the criticised lap. Tyre limit: 95% of this season's earlier dry stints (${Object.entries(m.limit_live || {}).map(([k, x]) => `${k.toLowerCase()} ${x}`).join(', ')} laps).</p>`;
  const inst = m.instant ? `<p class="note"><b>Instant incident call.</b> Stroll's stop seen ${m.instant.alert} s after it began. ${m.instant.firm ? `Firm ${m.instant.firm.call} at +${m.instant.firm.t} s, ${m.instant.firm.m} m before the last point to commit, ${(m.instant.last - m.instant.firm.t).toFixed(1)} s before the last chance (+${m.instant.last} s). Expected gain ${one(m.instant.firm.gain)} pts.` : 'No firm call before the last chance.'} Each update takes about ${m.instant.ms} ms.</p>` : '';
  return `<section class="block"><h3>Best decision and when (new, with hindsight)</h3>
    <span class="chip ${v[0]}">${esc(v[1])}</span>
    ${c.mtext ? `<p>${esc(c.mtext)}</p>` : ''}
    <div class="stats"><div><b>${esc(lapTxt)}</b><span>${m.team_best ? `Best other: ${esc(b.plan.toLowerCase())}` : esc(b.plan)}</span></div>
      <div><b>${one(b.gain)} pts</b><span>${m.team_best ? 'best other plan against the team' : "over the team's plan"} (±${b.se.toFixed(2)})</span></div>
      <div><b>${m.team_best ? pc(b.team_win) : `${pc(b.team_win)} → ${pc(b.win)}`}</b><span>simulated win chance${m.team_best ? ", team's plan" : ''}</span></div></div>
    <p class="note">Model versions: ${m.pos} of ${m.versions.length} see a gain, ${m.over1} see 1 point or more (range ${one(m.lo)} to ${one(m.hi)}).</p>
    ${m.real_points == null ? '' : `<p class="${Math.abs(b.team_points - m.real_points) > 5 ? 'warn' : 'note'}"><b>Check against the real race.</b> The team's real plan scores ${b.team_points.toFixed(1)} points in the simulator; ${esc(c.car)} really scored ${m.real_points}.${Math.abs(b.team_points - m.real_points) > 5 ? ' The simulator is far from the real result here, so treat this map with care.' : ''}</p>`}
    ${mapChart(c)}
    <details><summary>See every lap and version</summary><div class="wrap"><table>
      <thead><tr><th>Next stop</th><th>Best plan</th><th>Points vs team</th><th>±</th></tr></thead>
      <tbody>${m.by_lap.map(r => `<tr><td>${r.lap || 'none'}</td><td>${esc(r.plan)}</td><td>${one(r.gain)}</td><td>${r.se.toFixed(2)}</td></tr>`).join('')}</tbody></table>
      <table style="margin-top:12px"><thead><tr><th>Model version</th><th>Best plan vs team, points</th></tr></thead>
      <tbody>${m.versions.map(r => `<tr><td>${esc(r.name)}</td><td>${one(r.gain)}</td></tr>`).join('')}</tbody></table></div></details>
    ${gap}${live}${inst}</section>`;
}

function wireMap(c) {
  const box = $('#mchart'), tip = $('#mtip');
  if (!box) return;
  const all = c.map.by_lap.filter(r => r.lap > 0).concat(c.map.by_lap.filter(r => r.lap === 0));
  box.querySelectorAll('.mbar').forEach(el => {
    const show = () => {
      const r = all[+el.dataset.i], a = el.getBoundingClientRect(), o = box.getBoundingClientRect();
      tip.textContent = `${r.lap ? 'Lap ' + r.lap : 'No further stop'}: ${r.plan}, ${one(r.gain)} pts (±${r.se.toFixed(2)})`;
      tip.hidden = false;
      const half = tip.offsetWidth / 2, cx = a.left - o.left + a.width / 2;
      tip.style.left = Math.min(o.width - half, Math.max(half, cx)) + 'px';
      tip.style.top = (a.top - o.top - 4) + 'px';
      el.classList.add('on');
    };
    const hide = () => { tip.hidden = true; el.classList.remove('on'); };
    el.addEventListener('pointerenter', show); el.addEventListener('pointerleave', hide);
  });
}

function renderCase() {
  const c = byId[current];
  $('#case').innerHTML = `<section class="block head">
      <span class="meta">CALL ${c.rank} · ROUND ${c.round} ${esc(c.race.toUpperCase())} · LAP ${c.lap} · ${esc(c.team.toUpperCase())}</span>
      <h2>${esc(c.title)}</h2>
      <div class="facts">
        <div><h3>Team's call</h3><span>${esc(c.call)}</span></div>
        <div class="quote"><h3>What critics said</h3><a href="${esc(c.src)}">“${esc(c.quote)}”</a><span class="sub">${esc(c.who)}</span></div>
        <div><h3>Best decision, with hindsight</h3><span class="chip ${verdict(c)[0]}">${esc(verdict(c)[1])}</span>
          ${c.map ? `<span class="sub">${c.map.team_best ? `Best other plan ${one(c.map.best.gain)} pts` : `${esc(c.map.best.plan)}, ${one(c.map.best.gain)} pts`}</span>` : ''}</div>
        <div><h3>PACE live call on lap ${c.lap}</h3>${liveNow(c)}</div>
      </div>
    </section>
    ${mapSection(c)}
    <section class="block"><details><summary>The old full review (graded only on lap ${c.lap})</summary><div class="card">
      <p><span class="chip ${c.chip[0]}">${esc(c.chip[1])}</span></p>
      <h3>Its read</h3><p>${esc(c.read)}</p><h3>Its question</h3><p>${esc(c.check)}</p>
      <h3>Its live call (old tyre limit)</h3><div style="display:grid;gap:3px">${liveCall(c.short)}</div></div></details></section>
    ${c.stats ? `<section class="block"><details><summary>The old review's model versions</summary><div style="display:grid;gap:12px">${oldEvidence(c)}</div></details></section>` : ''}
    ${reviewCard(c)}
    <section class="block"><h3>Sources</h3><div class="links">${c.sources.map(s => `<a href="${esc(s.u)}">${esc(s.n)}</a>`).join('')}</div></section>`;
  wireChart(c); wireMap(c);
}

function liveNow(c) {
  const r = c.map?.live?.find(x => x.lap === c.lap);
  if (!r) return '<span class="sub">Not run on this lap.</span>';
  return `<span><b>${esc(r.main)}</b>${r.fits ? ' ✓' : ''}</span>${r.second ? `<span class="sub">Or: ${esc(r.second.toLowerCase())}, ${one(r.gap)} pts${r.fits2 ? ' ✓' : ''}</span>` : ''}`;
}

function oldEvidence(c) {
  const s = c.stats;
  return `<div class="stats"><div><b>${s.over1} of ${s.n}</b><span>versions lose 1+ point</span></div>
    <div><b>${fmt(s.mean)}</b><span>average loss, points</span></div>
    <div><b>${fmt(s.min)}</b><span>smallest loss, points</span></div></div>${chart(c)}`;
}

function wireChart(c) {
  const chartEl = $('#chart'), tip = $('#tip');
  if (!chartEl) return;
  chartEl.querySelectorAll('.track').forEach(track => {
    const key = track.dataset.key;
    const clear = () => { tip.hidden = true; track.querySelectorAll('.on').forEach(e => e.classList.remove('on')); };
    track.addEventListener('pointermove', ev => {
      const r = track.getBoundingClientRect(), value = DOMAIN[0] + (ev.clientX - r.left) / r.width * (DOMAIN[1] - DOMAIN[0]);
      let best = 0;
      c.versions.forEach((v, i) => { if (Math.abs(v[key].gap - value) < Math.abs(c.versions[best][key].gap - value)) best = i; });
      clear();
      track.querySelector(`[data-i="${best}"]`).classList.add('on');
      const v = c.versions[best], box = chartEl.getBoundingClientRect();
      tip.textContent = `${v.name}: gap ${fmt(v[key].gap)}, loss ${fmt(v[key].loss)}`;
      tip.hidden = false;
      const half = tip.offsetWidth / 2, x = r.left - box.left + (v[key].gap - DOMAIN[0]) / (DOMAIN[1] - DOMAIN[0]) * r.width;
      tip.style.left = Math.min(box.width - half, Math.max(half, x)) + 'px';
      tip.style.top = (r.top - box.top - 2) + 'px';
    });
    track.addEventListener('pointerleave', clear);
  });
}

function renderForm() {
  const a = answers[current] || {};
  $('#questions').innerHTML = QS.map(q => `<fieldset><legend>${q.label}</legend><div class="opts">
    ${q.opts.map(([v, t]) => `<label class="opt"><input type="radio" id="${q.k}-${v}" name="${q.k}" value="${v}"${a[q.k] === v ? ' checked' : ''}><span>${t}</span></label>`).join('')}
  </div></fieldset>`).join('');
  $('#note').value = a.note || '';
  const i = DATA.findIndex(c => c.id === current);
  $('#prev').disabled = i === 0;
  $('#next').textContent = i === DATA.length - 1 ? 'Back to first' : 'Next call';
}

function go(id, scroll = true) {
  if (!byId[id]) id = DATA[0].id;
  flushNote();
  current = id;
  rail(); renderCase(); renderForm();
  if (location.hash.slice(1) !== id) { try { location.hash = id; } catch (e) {} }
  if (scroll) $('#desk').scrollIntoView({block: 'start'});
}

async function persist(id) {
  try { localStorage.setItem(KEY, JSON.stringify(answers)); } catch (e) {}
  if (!db) { setStatus('Kept in this browser only. Use Copy review to send it.'); return; }
  if (writing[id]) { again[id] = true; return; }
  writing[id] = true;
  setStatus('Saving…');
  try {
    do {
      again[id] = false;
      await db.collection('reviews').doc(id).set({...answers[id], updated_at: new Date().toISOString()});
    } while (again[id]);
    dirty[id] = false;
    setStatus('Saved');
  } catch (e) {
    setStatus('Could not save online. Your answers are kept in this browser. Use Copy review.');
  } finally { writing[id] = false; }
}

function change(id, field, value) {
  answers[id] = {...(answers[id] || {}), [field]: value};
  dirty[id] = true;
  rail();
  persist(id);
}

function flushNote() {
  if (!noteTimer) return;
  clearTimeout(noteTimer); noteTimer = null;
  change(current, 'note', $('#note').value);
}

function summary() {
  const name = (q, v) => q.opts.find(o => o[0] === v)?.[1] || '-';
  return DATA.map(c => {
    const a = answers[c.id] || {};
    return `${c.rank}. ${c.race} L${c.lap} ${c.car} (new map: ${verdict(c)[1]}; old review: ${c.chip[1]})\n   Team's call: ${name(QS[0], a.team_view)} | New best decision: ${name(QS[1], a.map_view)} | Old review: ${name(QS[2], a.pace_view)} | Post: ${name(QS[3], a.post)}\n   Note: ${a.note || '-'}`;
  }).join('\n');
}

async function connect() {
  try { db = await window.claude?.use?.('db'); } catch (e) { db = null; }
  if (!db) { setStatus('Kept in this browser only. Use Copy review to send it.'); return; }
  setStatus('Loading saved answers…');
  const slow = setTimeout(() => setStatus("Can't reach saved answers yet. New answers are kept in this browser."), 10000);
  db.collection('reviews').onSnapshot(snap => {
    if (!snap.metadata?.fromCache) { clearTimeout(slow); if ($('#status').textContent.startsWith('Loading') || $('#status').textContent.startsWith("Can't")) setStatus('Answers save automatically'); }
    let touched = false;
    snap.docs.forEach(d => {
      if (!byId[d.id] || dirty[d.id]) return;
      const {updated_at, ...body} = d.data() || {};
      if (JSON.stringify(body) !== JSON.stringify(answers[d.id] || {})) { answers[d.id] = body; touched = true; }
    });
    if (touched) {
      try { localStorage.setItem(KEY, JSON.stringify(answers)); } catch (e) {}
      rail();
      if (document.activeElement !== $('#note')) renderForm();
    }
  }, () => { clearTimeout(slow); setStatus('Saved answers are unavailable. New answers are kept in this browser.'); });
}

$('#rail').addEventListener('click', e => { const b = e.target.closest('button'); if (b) go(b.dataset.id); });
$('#questions').addEventListener('change', e => { if (e.target.name) change(current, e.target.name, e.target.value); });
$('#note').addEventListener('input', () => {
  clearTimeout(noteTimer);
  noteTimer = setTimeout(() => { noteTimer = null; change(current, 'note', $('#note').value); }, 700);
});
$('#prev').addEventListener('click', () => { const i = DATA.findIndex(c => c.id === current); if (i > 0) go(DATA[i - 1].id); });
$('#next').addEventListener('click', () => { const i = DATA.findIndex(c => c.id === current); go(DATA[(i + 1) % DATA.length].id); });
$('#copy').addEventListener('click', async () => {
  const text = summary(), box = $('#fallback');
  try { await navigator.clipboard.writeText(text); box.hidden = true; $('#copy').textContent = 'Copied'; setTimeout(() => { $('#copy').textContent = 'Copy review'; }, 1600); }
  catch (e) { box.hidden = false; box.value = text; box.focus(); box.select(); }
});
window.addEventListener('hashchange', () => { const id = location.hash.slice(1); if (id !== current && byId[id]) go(id); });
go(byId[location.hash.slice(1)] ? location.hash.slice(1) : DATA[0].id, false);
connect();
"""

HTML = """<title>PACE Ten-Call Review</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500&display=swap">
<style>/*CSS*/</style>
<div class="page">
  <header class="top">
    <div><p class="eyebrow">PACE-F1 · 2026 · rounds 1–20</p><h1>Ten-Call Review</h1>
      <p class="lead">For each criticised call, PACE now shows the best decision for that car and when it was open, with hindsight, and whether live mode could have seen it. Australia covers both Ferraris, so ten calls make eleven cars.</p></div>
    <div class="prog"><span class="count" id="count"></span><span class="bar"><i id="bar"></i></span><button type="button" id="copy">Copy review</button></div>
  </header>
  <textarea id="fallback" hidden aria-label="Your review as text"></textarea>
  <div class="desk" id="desk">
    <nav class="rail" id="rail" aria-label="The ten calls"></nav>
    <main class="case" id="case"></main>
    <form class="form" id="form" onsubmit="return false">
      <h3>Your review</h3>
      <div id="questions" style="display:grid;gap:14px"></div>
      <label class="lbl" for="note">Notes<textarea id="note" placeholder="What did PACE miss, or what would you add?"></textarea></label>
      <div class="status" id="status" role="status"></div>
      <div class="nav"><button type="button" id="prev">Previous</button><button type="button" id="next">Next call</button></div>
    </form>
  </div>
  <footer>Points come from PACE's own simulator. The list and laps were fixed before PACE ran. The best-decision map uses hindsight (the real flags and retirements), so it says what was best, not what a team could know; the live table says what PACE could know. The old review's rule still stands: alternatives are not mistakes.</footer>
</div>
<script>/*JS*/</script>
"""


def main() -> None:
    data = json.dumps(build(), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out = HTML.replace("/*CSS*/", CSS).replace("/*JS*/", JS.replace("/*DATA*/", data))
    path = HERE / "review.html"
    path.write_text(out, encoding="utf-8")
    print(path, len(out))


if __name__ == "__main__":
    main()

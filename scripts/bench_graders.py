"""E1: the PACE grade against simpler ways to judge a call, on the same decision points (D-105).

    python scripts/bench_graders.py --year 2024 [--review-dir DIR] [--hindsight FILE]

Every grader answers the same question for every reviewed point: "was this call
a mistake?" (flagged) or not. The graders are:

* **outcome**: what a hindsight review does. Take the cars within NEIGHBOURS
  places of the reviewed car at the call. Flag the call if, by the finish, the
  car lost at least 2 places net to them (cars behind that finished ahead, less
  cars ahead that finished behind). It uses only the result, and it does not
  blame the car for the places every car loses when it stops.
* **typical-team**: conformity to common practice. The behaviour model the
  simulator uses for rivals (trained on earlier seasons only) gives each real
  call the probability that a typical team would make the same choice (pit or
  stay out) in that state. The grader flags the most unusual TYPICAL_TAIL of
  each kind of call, with the cut-off set on the previous season's real calls,
  scored out of sample by a policy trained before that season. A
  per-lap probability cannot be used directly, because stops are rare on any one
  lap, and the median real stop gets under 0.07.
* **point-sim**: a decision-time simulator used naively. One model version (the
  snapshot), the team's own later plan, and a flag when the estimated loss is at
  least delta, with no evidence test. This is the "recommended call differs from
  the executed one, by enough" reading of a strategy simulator such as Pitwall.
* **hindsight-sim** (optional, from `bench_hindsight.py`): the same simulator
  fitted on the whole race, with the real rival plans and neutralisations. This
  is a post-race re-simulation in Heilmeier's style. Flag when its loss is at
  least delta.
* **robust-loss**: PACE without evidence. Flag when the robust loss (the smallest
  over the model versions) is at least delta.
* **single-e**: PACE with evidence but one model version. e-BH over the snapshot
  version's e-values.
* **pace**: the locked grade. Robust e-value over the model versions, e-BH at
  q = 0.1 over the season.

Reported per grader:

* the flag rate;
* the **luck gap**: how much more often the grader flags a call when the
  following laps went against it, counting only neutralisations nobody was
  warned of (no flag, yellow or incident at the call). Luck is compared within
  each kind of call, so a grader that simply flags stops more than stays shows
  no gap. A stop followed by a neutralisation had worse luck than a stop without
  one; a stay without a neutralisation had worse luck than a stay with one (the
  cheap stop never came). The gap is the mean over the two kinds of
  flag rate (worse luck) minus flag rate (better luck). The **luck AUC** asks the
  same of the grader's continuous score, as the chance that a worse-luck call
  scores worse than a better-luck call of the same kind. 0.5 means the score
  ignores luck. Luck is a neutralisation within LUCK_LAPS laps
  after the call: good luck for a car that stayed out (a cheap stop is coming),
  bad luck for a car that pitted. A grader that judges the decision, not the
  outcome, should show no gap;
* agreement with the expert's blind labels on the dev cases: flags on calls the
  expert found defensible (false alarms), and on questionable or wrong ones.

Writes artifacts/bench/graders_<year>.json and .md.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT

DELTA = 2.0
Q = 0.1
LUCK_LAPS = 5
NEIGHBOURS = 3
TYPICAL_TAIL = 0.05
POINTS = np.array([25, 18, 15, 12, 10, 8, 6, 4, 2, 1] + [0] * 20, dtype=float)


def race_facts(year: int, rnd: int) -> tuple[dict, dict, set[int]]:
    """Position at the end of each lap, the classified finish, and laps with a SC or VSC."""
    from pace_f1.review.realstate import _race_laps
    from pace_f1.settings import SILVER_DIR

    L = _race_laps(year, rnd)
    pos = {(d, int(k)): p for d, k, p in zip(L.driver_id, L.lap_number, L.position)}
    R = pd.read_parquet(SILVER_DIR / "results.parquet")
    R = R[(R.year == year) & (R["round"] == rnd) & (R.session_id == "R")]
    classified = R.classified_position.astype(str).str.fullmatch(r"\d+")
    finish = dict(zip(R.driver_id[classified], R.finish_position[classified].astype(float)))
    ts = L.groupby("lap_number").track_status.apply(lambda s: "".join(s.dropna().astype(str)))
    neutral = {int(k) for k, s in ts.items() if "4" in s or "6" in s}
    return pos, finish, neutral


def places_lost(pos: dict, finish: dict, driver: str, lap: int) -> float:
    """Net places lost by the finish to the cars within NEIGHBOURS places at the call."""
    p0 = pos.get((driver, lap - 1))
    if p0 is None or pd.isna(p0) or driver not in finish:
        return np.nan
    lost = 0
    for (d, k), p in pos.items():
        if k != lap - 1 or d == driver or d not in finish or pd.isna(p) or abs(p - p0) > NEIGHBOURS:
            continue
        if p > p0 and finish[d] < finish[driver]:
            lost += 1
        elif p < p0 and finish[d] > finish[driver]:
            lost -= 1
    return float(lost)


def auc(bad: pd.Series, good: pd.Series) -> float | None:
    """P(a bad-luck score exceeds a good-luck score), ties counted half."""
    bad, good = bad.dropna().to_numpy(float), good.dropna().to_numpy(float)
    if not len(bad) or not len(good):
        return None
    gt = (bad[:, None] > good[None, :]).mean()
    eq = (bad[:, None] == good[None, :]).mean()
    return round(float(gt + 0.5 * eq), 3)


def ebh(e: np.ndarray, q: float) -> np.ndarray:
    m = len(e)
    order = np.argsort(-e)
    k = np.arange(1, m + 1)
    ok = e[order] >= m / (k * q)
    rej = np.zeros(m, dtype=bool)
    if ok.any():
        rej[order[: int(k[ok].max())]] = True
    return rej


def typical_team(year: int) -> pd.DataFrame:
    """P(the team's pit/stay choice) under the typical-team policy, and the unusual-call flag."""
    from pace_f1.behaviour.dataset import FEATURES, add_circuit_prior
    from pace_f1.review.policy import DECISIONS, load_policy

    D = pd.read_parquet(DECISIONS)
    # the cut-off comes from last season, scored out of sample like this one
    past, cur = D[D.year == year - 1].copy(), D[D.year == year].copy()
    for d, y in ((past, year - 1), (cur, year)):
        d["circuit_prior"] = add_circuit_prior(d, D[D.year < y])
        p = load_policy(y).pit.predict_proba(d[FEATURES])[:, 1]
        d["p_choice"] = np.where(d.pit == 1, p, 1.0 - p)
    cut = {k: float(np.quantile(past.p_choice[past.pit == k], TYPICAL_TAIL)) for k in (0, 1)}
    cur["typical-team"] = cur.p_choice < cur.pit.map(cut)
    cur["s_typical-team"] = 1.0 - cur.p_choice
    return cur[["round", "driver_id", "lap", "pit", "typical-team", "s_typical-team"]]


def build(year: int, review_dir: Path, hindsight: Path | None) -> pd.DataFrame:
    V = pd.read_json(review_dir / "verdicts.jsonl", lines=True)
    V = V[V.src == "main"].copy()            # incident points are judged by the same rule; kept apart here
    arms = pd.concat([pd.read_parquet(f) for f in sorted(review_dir.glob("arms_R*.parquet"))], ignore_index=True)
    key = ["round", "driver_id", "lap"]
    snap = arms[(arms.model == "snapshot") & (arms.continuation == "own")]
    # the deepest stage available per point: full beats screen
    snap = snap.assign(_o=snap.stage.map({"full": 0, "screen": 1})).sort_values("_o").drop_duplicates(key)
    V = V.merge(snap[key + ["loss_points", "e"]].rename(columns={"loss_points": "snap_loss", "e": "snap_e"}),
                on=key, how="left")
    facts = {r: race_facts(year, int(r)) for r in V["round"].unique()}
    rows = []
    for r in V.itertuples():
        pos, finish, neutral = facts[r.round]
        lost = places_lost(pos, finish, r.driver_id, r.lap)
        stayed = r.team_call == "STAY"
        # only luck nobody could see coming: no flag, yellow precursor or incident at the call
        warned = any(w in str(r.reasons) for w in ("precursor", "neutral", "incident"))
        neut = not warned and any(k in neutral for k in range(r.lap + 1, r.lap + 1 + LUCK_LAPS))
        rows.append({"round": r.round, "driver_id": r.driver_id, "lap": r.lap, "grade": r.grade,
                     "abstained": r.grade == "abstained", "team_call": r.team_call, "stayed": stayed,
                     "warned": warned, "event": neut,
                     "luck": "good" if neut and stayed else "bad" if neut else "none",
                     "outcome": bool(pd.notna(lost) and lost >= 2), "s_outcome": lost,
                     "finished": bool(pd.notna(lost)),
                     "s_point-sim": r.snap_loss, "s_robust-loss": r.robust_loss_points,
                     "s_single-e": r.snap_e, "s_pace": r.robust_loss_points,
                     "point-sim": bool(pd.notna(r.snap_loss) and r.snap_loss >= DELTA),
                     "robust-loss": bool(pd.notna(r.robust_loss_points) and r.robust_loss_points >= DELTA),
                     "snap_e": float(r.snap_e) if pd.notna(r.snap_e) else 1.0,
                     "pace": bool(r.flagged)})
    df = pd.DataFrame(rows)
    df["single-e"] = ebh(df.snap_e.to_numpy(), Q)
    tt = typical_team(year)
    df = df.merge(tt, on=["round", "driver_id", "lap"], how="left")
    # a decision row must agree with the call: its pit label is the team's choice
    agree = df.pit.notna() & ((df.pit == 1) == (df.team_call != "STAY"))
    df.loc[~agree, ["typical-team", "s_typical-team"]] = np.nan
    if hindsight and hindsight.exists():
        h = pd.read_json(hindsight, lines=True)[key + ["loss_points"]].rename(columns={"loss_points": "h_loss"})
        df = df.merge(h, on=key, how="left")
        df["hindsight-sim"] = df.h_loss.notna() & (df.h_loss >= DELTA)
        df["s_hindsight-sim"] = df.h_loss
        df.loc[df.h_loss.isna(), "hindsight-sim"] = np.nan
    return df


GRADERS = ["outcome", "typical-team", "point-sim", "hindsight-sim", "robust-loss", "single-e", "pace"]


def summarise(df: pd.DataFrame, cases: list[dict]) -> dict:
    judged = df[~df.abstained & df.finished]          # same population for every grader
    out = {"points": len(judged), "luck_events": judged.luck.value_counts().to_dict(), "graders": {}}
    # luck within each kind of call, among calls with no warning at the call
    unw = judged[~judged.warned]
    worse = (~unw.stayed & unw.event) | (unw.stayed & ~unw.event)
    lab = {(c["round"], c["driver"], c["lap"]): c["author_verdict"] for c in cases if c.get("kind") != "planted"
           and c.get("src", "main") == "main"}
    for g in GRADERS:
        if g not in judged or judged[g].isna().all():
            continue
        d = judged[judged[g].notna()]
        f = d[g].astype(bool)
        bad, good = f[d.luck == "bad"], f[d.luck == "good"]
        none = f[d.luck == "none"]
        u = unw[unw[g].notna()]
        w = worse.loc[u.index]
        gaps, aucs = [], []
        for kind in (True, False):                     # stays, then stops
            k = u.stayed == kind
            fw, fb = u.loc[k & w, g].astype(bool), u.loc[k & ~w, g].astype(bool)
            if len(fw) and len(fb):
                gaps.append(float(fw.mean() - fb.mean()))
                a_ = auc(u.loc[k & w, "s_" + g], u.loc[k & ~w, "s_" + g])
                if a_ is not None:
                    aucs.append(a_)
        labelled = d[[(r, dr, l) in lab for r, dr, l in zip(d["round"], d.driver_id, d.lap)]]
        verdict = [lab[(r, dr, l)] for r, dr, l in zip(labelled["round"], labelled.driver_id, labelled.lap)]
        lf = labelled[g].astype(bool).to_numpy(dtype=bool)
        ok = np.array([v == "defensible" for v in verdict], dtype=bool)   # empty when a season has no labels
        out["graders"][g] = {
            "n": len(d), "flag_rate": round(float(f.mean()), 4), "flags": int(f.sum()),
            "flag_rate_bad_luck": round(float(bad.mean()), 4) if len(bad) else None,
            "flag_rate_no_event": round(float(none.mean()), 4) if len(none) else None,
            "flag_rate_good_luck": round(float(good.mean()), 4) if len(good) else None,
            "luck_gap": round(float(np.mean(gaps)), 4) if gaps else None,
            "luck_auc": round(float(np.mean(aucs)), 3) if aucs else None,
            "expert_cases": len(labelled),
            "false_alarms_on_defensible": f"{int(lf[ok].sum())}/{int(ok.sum())}",
            "flags_on_questionable": f"{int(lf[~ok].sum())}/{int((~ok).sum())}"}
    return out


def to_md(year: int, s: dict, version: str) -> str:
    hdr = ("| grader | flag rate | flags | bad luck | no event | good luck | luck gap | luck AUC "
           "| false alarms (defensible) | flags (questionable) |\n|---|---|---|---|---|---|---|---|---|---|\n")
    def pct(x, sign=False):
        return "–" if x is None else (f"{x:+.1%}" if sign else f"{x:.1%}")

    rows = "".join(f"| {g} | {pct(v['flag_rate'])} | {v['flags']} | {pct(v['flag_rate_bad_luck'])} | "
                   f"{pct(v['flag_rate_no_event'])} | {pct(v['flag_rate_good_luck'])} | "
                   f"{pct(v['luck_gap'], sign=True)} | {v['luck_auc'] if v['luck_auc'] is not None else '–'} | "
                   f"{v['false_alarms_on_defensible']} | "
                   f"{v['flags_on_questionable']} |\n"
                   for g, v in s["graders"].items())
    return (f"# E1 graders, {year} (review {version})\n\n{s['points']} judged points that finished; luck events "
            f"within {LUCK_LAPS} laps: {s['luck_events']}.\n\n" + hdr + rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--review-dir", default=None)
    ap.add_argument("--hindsight", default=None, help="jsonl from scripts/bench_hindsight.py")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    rd = Path(a.review_dir) if a.review_dir else ARTIFACT_DIR / "review" / str(a.year)
    hs = Path(a.hindsight) if a.hindsight else ARTIFACT_DIR / "bench" / f"hindsight_{a.year}.jsonl"
    df = build(a.year, rd, hs)
    cf = PROJECT_ROOT / "data" / "eval" / f"pace_eval_{a.year}_dev.jsonl"
    cases = [json.loads(x) for x in cf.read_text(encoding="utf-8").splitlines() if x.strip()] if cf.exists() else []
    s = summarise(df, cases)
    version = str(pd.read_json(rd / "verdicts.jsonl", lines=True).review_version.iat[0])
    s["review_version"] = version
    out = ARTIFACT_DIR / "bench"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"graders_{a.year}.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    md = to_md(a.year, s, version)
    (out / f"graders_{a.year}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()

"""Locked verdicts and decision episodes (D-96).

Every reviewed decision point gets one verdict record: the grade the simulator's
evidence gives (`review.card.grade`), the calls, the robust losses, the e-values
at the mistake δ (1 point) and the blunder δ (2 points), and the flag level the
season test gives (D-109: 1 mistake, 2 blunder). The records are written once
per review version with a fingerprint each, before any research, race-report or
outcome tool runs, so a later change is visible. The author can change a grade;
the change is appended to an overrides file and the original stays.

Consecutive laps of one choice are one decision: staying out on laps 20, 21 and
22 and the stop on lap 23 belong to the same stint, so points are grouped into
episodes (driver, stint, green or flag) and flags are counted per episode.

    python -m pace_f1.agent.verdict --year 2024            # lock (refuses to relock)
    python -m pace_f1.agent.verdict --year 2024 --verify   # check every fingerprint
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from pace_f1.review import stats
from pace_f1.review.card import grade, losing_share
from pace_f1.settings import ARTIFACT_DIR, SILVER_DIR

DELTA = 1.0                 # the mistake δ in points (D-109); places are not tested (D-110)
DELTA_BLUNDER = 2.0         # the blunder δ in points
Q = 0.1
GRADE_ORDER = ["abstained", "best", "fine", "alternative", "mistake", "blunder"]
KEY = ["year", "round", "driver_id", "lap", "src"]


def review_dir(year: int) -> Path:
    return ARTIFACT_DIR / "review" / str(year)


def _robust_e(g: pd.DataFrame, delta: float = DELTA) -> float:
    """Robust points e-value at δ over a point's arms (the season summary's computation, D-110)."""
    es = []
    for r in g.itertuples(index=False):
        dp = np.array(json.loads(r.d_points))
        es.append(1.0 if dp.size == 0 else stats.betting_evalue(dp, delta, r.bound_points))
    return float(stats.robust_evalue(es)) if es else 1.0


def _stints(year: int) -> dict[tuple[int, str], list[int]]:
    pe = pd.read_parquet(SILVER_DIR / "pit_events.parquet")
    pe = pe[(pe["year"] == year) & (pe["session_id"] == "R")]
    return {(int(r), str(d)): sorted(int(x) for x in g["lap_number"]) for (r, d), g in pe.groupby(["round", "driver_id"])}


def episode_id(year: int, rnd: int, driver: str, lap: int, flagged_point: bool,
               stops: dict[tuple[int, str], list[int]]) -> str:
    """The stint the decision belongs to: stops made before this lap, plus 1."""
    stint = 1 + sum(1 for s in stops.get((rnd, driver), []) if s < lap)
    return f"{year}-R{rnd:02d}-{driver}-S{stint}" + ("-flag" if flagged_point else "")


def build_verdicts(year: int) -> pd.DataFrame:
    """One record per decision point (main and incident), from the review outputs."""
    from pace_f1.review.constraints import withheld
    from pace_f1.review.race import REVIEW_VERSION, require_current

    d = review_dir(year)
    summ = json.loads((d / "summary_dev.json").read_text())
    if summ.get("review_version") != REVIEW_VERSION:
        raise RuntimeError("season summary predates the current review version")
    # the frozen reviewer's flags, known cases kept (scripts/summarise_review.py, "final")
    final = summ["final"]
    flagged = {tuple(k) for k in final[str(DELTA)].get(f"flagged_q{Q}", [])}
    blunder = {tuple(k) for k in final[str(DELTA_BLUNDER)].get(f"flagged_q{Q}", [])}
    held = {tuple(k[:3]): k[3] for d in (DELTA, DELTA_BLUNDER) for k in final[str(d)].get(f"withheld_q{Q}", [])}
    conf = [pd.read_parquet(f) for f in sorted(d.glob("confirm_R*.parquet"))]
    conf = pd.concat([c for c in conf if len(c)], ignore_index=True) if any(len(c) for c in conf) else None
    stops = _stints(year)
    rows = []
    for src, pat in (("main", "arms_R*.parquet"), ("inc", "arms_inc_R*.parquet")):
        files = [pd.read_parquet(f) for f in sorted(d.glob(pat))]
        files = [f for f in files if len(f) and "driver_id" in f]
        if not files:
            continue
        arms = pd.concat(files, ignore_index=True)
        require_current(arms)
        for (rnd, drv, lap), g in arms.groupby(["round", "driver_id", "lap"]):
            rnd, lap = int(rnd), int(lap)
            k3 = (rnd, str(drv), lap)
            flag_kind = None if g.flag.isna().all() or str(g.flag.iat[0]) in ("", "None") else str(g.flag.iat[0])
            base = {"year": year, "round": rnd, "driver_id": str(drv), "lap": lap, "src": src,
                    "reasons": str(g.reasons.iat[0]), "flag_kind": flag_kind,
                    "team_call": str(g.actual.iat[0]),
                    "episode": episode_id(year, rnd, str(drv), lap, flag_kind is not None, stops)}
            if (g.model == "abstain").all():
                rows.append(base | {"stage": "abstained", "simulator_call": None, "grade": "abstained",
                                    "abstain_reason": str(g.selected_note.iat[0]).removeprefix("abstained: "),
                                    "robust_loss_points": 0.0, "robust_loss_positions": 0.0, "e_robust": 1.0,
                                    "e_robust_blunder": 1.0, "flagged": False, "flag_level": 0, "n_worlds": 0,
                                    "withheld": None, "n_arms": 0})
                continue
            use = g[g.stage == "full"] if (g.stage == "full").any() else g[g.stage == "screen"]
            stage = "full" if (g.stage == "full").any() else "screen"
            ev = use
            if src == "main" and conf is not None:
                c = conf[(conf["round"] == rnd) & (conf.driver_id == drv) & (conf.lap == lap)]
                if len(c):
                    ev, stage = c, "confirm"
            stopped = stage == "confirm" and "confirm_stopped" in ev and bool(ev.confirm_stopped.iat[0])
            level = 0 if src != "main" else 2 if k3 in blunder else 1 if k3 in flagged else 0
            loss_pts, loss_pos = float(use.loss_points.min()), float(use.loss_positions.min())
            rows.append(base | {
                "stage": stage, "simulator_call": str(use.selected.mode().iat[0]),
                "robust_loss_points": round(loss_pts, 4), "robust_loss_positions": round(loss_pos, 4),
                "e_robust": round(0.0 if stopped else _robust_e(ev), 6),
                "e_robust_blunder": round(0.0 if stopped else _robust_e(ev, DELTA_BLUNDER), 6),
                "flagged": level > 0, "flag_level": level, "n_worlds": int(max(len(json.loads(x)) for x in ev.d_points)),
                "withheld": held.get(k3) if src == "main" else None,
                "grade": grade(loss_pts, loss_pos, level, losing_share(list(zip(use.loss_points, use.loss_positions)))),
                "abstain_reason": None, "n_arms": int(len(use))})
    out = pd.DataFrame(rows)
    out.insert(0, "review_version", REVIEW_VERSION)
    return out.sort_values(KEY).reset_index(drop=True)


def fingerprint(rec: dict) -> str:
    body = {k: v for k, v in rec.items() if k not in ("fingerprint", "locked_at")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
            for r in json.loads(df.to_json(orient="records"))]


def lock(year: int, relock: bool = False) -> Path:
    """Write the season's verdicts once per review version, each with a fingerprint."""
    df = build_verdicts(year)
    path = review_dir(year) / "verdicts.jsonl"
    if path.exists() and not relock:
        first = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        if first.get("review_version") == df.review_version.iat[0]:
            raise RuntimeError(f"{path} already locked for {first['review_version']}; pass relock to replace it")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = []
    for rec in _records(df):
        rec["fingerprint"] = fingerprint(rec)
        rec["locked_at"] = now
        lines.append(json.dumps(rec, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def load(year: int, verify: bool = True) -> pd.DataFrame:
    path = review_dir(year) / "verdicts.jsonl"
    recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if verify:
        bad = [r for r in recs if fingerprint(r) != r["fingerprint"]]
        if bad:
            raise RuntimeError(f"{len(bad)} verdicts changed after locking, first {bad[0]['episode']} L{bad[0]['lap']}")
    return pd.DataFrame(recs)


def override(year: int, key: tuple, new_grade: str, by: str, reason: str) -> None:
    """The author's grade change, appended; the locked verdict is never edited."""
    if new_grade not in GRADE_ORDER:
        raise ValueError(f"unknown grade {new_grade}")
    v = load(year)
    m = (v["round"] == key[0]) & (v.driver_id == key[1]) & (v.lap == key[2]) & (v.src == (key[3] if len(key) > 3 else "main"))
    if m.sum() != 1:
        raise ValueError(f"no single verdict for {key}")
    r = v[m].iloc[0]
    row = {"round": int(r["round"]), "driver_id": r.driver_id, "lap": int(r.lap), "src": r.src,
           "original_grade": r.grade, "original_fingerprint": r.fingerprint, "grade": new_grade,
           "by": by, "reason": reason, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with open(review_dir(year) / "verdict_overrides.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def with_overrides(year: int) -> pd.DataFrame:
    """Verdicts with `grade_final`: the latest author change where there is one."""
    v = load(year)
    v["grade_final"] = v["grade"]
    path = review_dir(year) / "verdict_overrides.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            o = json.loads(line)
            m = (v["round"] == o["round"]) & (v.driver_id == o["driver_id"]) & (v.lap == o["lap"]) & (v.src == o["src"])
            if (v.loc[m, "fingerprint"] == o["original_fingerprint"]).all():
                v.loc[m, "grade_final"] = o["grade"]
    return v


def episodes(v: pd.DataFrame) -> pd.DataFrame:
    """One row per decision episode: worst grade, any flag, and the costliest point."""
    rank = {g: i for i, g in enumerate(GRADE_ORDER)}
    col = "grade_final" if "grade_final" in v else "grade"
    rows = []
    for ep, g in v.groupby("episode"):
        judged = g[g[col] != "abstained"]
        worst = max(judged[col], key=rank.get) if len(judged) else "abstained"
        top = (judged if len(judged) else g).sort_values("robust_loss_points", ascending=False).iloc[0]
        rows.append({"episode": ep, "year": int(top.year), "round": int(top["round"]), "driver_id": top.driver_id,
                     "laps": f"{int(g.lap.min())}-{int(g.lap.max())}", "n_points": len(g),
                     "n_abstained": int((g[col] == "abstained").sum()), "grade": worst,
                     "flagged": bool(g.flagged.any()), "worst_lap": int(top.lap),
                     "worst_loss_points": float(top.robust_loss_points)})
    return pd.DataFrame(rows)


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--relock", action="store_true")
    a = ap.parse_args()
    if a.verify:
        v = load(a.year)
        print(f"{len(v)} verdicts, all fingerprints match")
    else:
        print(f"locked -> {lock(a.year, relock=a.relock)}")
        v = load(a.year)
    ep = episodes(v)
    print(v.grade.value_counts().to_string())
    print(f"{len(ep)} episodes; grades:", ep.grade.value_counts().to_dict(), "| flagged:", int(ep.flagged.sum()))


if __name__ == "__main__":
    _main()

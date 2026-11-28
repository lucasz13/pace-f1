"""Prepare the review-card inputs for the calls PACE disagrees with (docs/top10_2026_protocol.md).

    python scripts/top10_cards.py prepare   # re-evaluate them, write arms and locked verdicts for the agent
    python scripts/top10_cards.py check     # run the agent's tools once, no AI
    python scripts/top10_cards.py run       # the paid step: one card per call, limit $3.50
    python scripts/top10_cards.py cleanup   # move the inputs to artifacts/review/2026_top10/agent_inputs

The agent's tools read artifacts/review/2026/. These files hold the disagreeing calls only, so they are
moved away afterwards and a later season review starts clean.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import pandas as pd

from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT

YEAR, D, T = 2026, ARTIFACT_DIR / "review" / "2026", ARTIFACT_DIR / "review" / "2026_top10"
FILES = "arms_R*.parquet", "verdicts.jsonl"


def cases() -> list[dict]:
    done = json.loads((T / "top10.json").read_text(encoding="utf-8"))
    return [c for c in done if c["label"] in ("disagrees", "likely mistake")]


def prepare() -> None:
    from pace_f1.agent import verdict as V
    from pace_f1.review.card import grade, losing_share
    from pace_f1.review.oracle import race_context
    from pace_f1.review.points import decision_points
    from pace_f1.review.policy import load_policy
    from pace_f1.review.race import REVIEW_VERSION, review_point

    D.mkdir(parents=True, exist_ok=True)
    if list(D.glob("arms_R*.parquet")) or (D / "verdicts.jsonl").exists():
        sys.exit(f"{D} is not empty")
    policy, stops, recs = load_policy(YEAR), V._stints(YEAR), []
    for rnd in sorted({c["round"] for c in cases()}):
        ctx = race_context(YEAR, rnd, policy)
        pts = {(p.driver_id, p.lap): p for p in decision_points(ctx.year, rnd, ctx.real, ctx.ids, ctx.race.total_laps)}
        pts = {**{(p.driver_id, p.lap): p for p in decision_points(ctx.year, rnd, ctx.real, ctx.ids,
                                                                   ctx.race.total_laps, every_lap=True)}, **pts}
        frames = []
        for c in [c for c in cases() if c["round"] == rnd]:
            p = pts[(c["driver"], c["lap_used"])]
            a = pd.DataFrame(review_point(ctx, p, full=True, early_stop=False))
            frames.append(a)
            use = a[a.stage == "full"]
            lp, lq = float(use.loss_points.min()), float(use.loss_positions.min())
            if abs(lp - c["robust_loss_points"]) > 0.011:
                sys.exit(f"{c['driver']}: rerun loss {lp:.3f} differs from {c['robust_loss_points']}")
            flag = None if use.flag.isna().all() or str(use.flag.iat[0]) in ("", "None") else str(use.flag.iat[0])
            rec = {"review_version": REVIEW_VERSION, "year": YEAR, "round": rnd, "driver_id": c["driver"],
                   "lap": p.lap, "src": "main", "reasons": str(use.reasons.iat[0]), "flag_kind": flag,
                   "team_call": str(use.actual.iat[0]),
                   "episode": V.episode_id(YEAR, rnd, c["driver"], p.lap, flag is not None, stops), "stage": "full",
                   "simulator_call": str(use.selected.mode().iat[0]),
                   "grade": grade(lp, lq, 0, losing_share(list(zip(use.loss_points, use.loss_positions)))),
                   "abstain_reason": None, "robust_loss_points": round(lp, 4), "robust_loss_positions": round(lq, 4),
                   "e_robust": round(V._robust_e(use), 6), "e_robust_blunder": round(V._robust_e(use, V.DELTA_BLUNDER), 6),
                   "flagged": False, "flag_level": 0, "n_worlds": int(max(len(json.loads(x)) for x in use.d_points)),
                   "withheld": None, "n_arms": int(len(use))}
            if rec["grade"] != c["grade"]:
                sys.exit(f"{c['driver']}: grade {rec['grade']} differs from {c['grade']}")
            rec["fingerprint"] = V.fingerprint(rec)
            rec["locked_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            recs.append(rec)
            print(f"{c['race']} {c['driver']} L{p.lap}: reproduced, grade {rec['grade']}, min loss {lp:.2f}", flush=True)
        pd.concat(frames, ignore_index=True).to_parquet(D / f"arms_R{rnd:02d}.parquet", index=False)
    (D / "verdicts.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    print(f"{len(recs)} verdicts locked for the agent")


def check() -> None:
    from pace_f1.agent import tools
    for c in cases():
        s = tools.Session(YEAR, c["round"])
        d, lap = c["driver"], c["lap_used"]
        got = {"get_decision": tools.get_decision(s, d, lap), "simulate": tools.simulate(s, d, lap),
               "tyre_inventory": tools.tyre_inventory(s, d, lap), "circuit_card": tools.circuit_card(s),
               "race_timeline": tools.race_timeline(s, lap)}
        print(c["race"], d, {k: len(json.dumps(v)) for k, v in got.items()}, got["simulate"]["verdict"]["grade"], flush=True)


def _cost(path) -> float:
    d = json.loads(path.read_text(encoding="utf-8"))
    runs = d.get("earlier", []) + [{"master": d.get("master"), "checker": d.get("checker")}]
    return sum(((r.get("master") or {}).get("cost_usd") or 0) + ((r.get("checker") or {}).get("cost_usd") or 0)
               for r in runs)


def run(limit: float = 3.50) -> None:
    """One card per disagreeing call; a card starts only if the last card's cost still fits the limit."""
    spent, last = 0.0, 0.6
    for c in cases():
        out = ARTIFACT_DIR / "agents" / "master" / str(YEAR) / f"{YEAR}_{c['round']}_{c['driver']}_{c['lap_used']}.json"
        if not out.exists():
            if spent + last > limit:
                print(f"SKIPPED {c['race']} {c['driver']}: ${spent:.2f} spent, limit ${limit:.2f}", flush=True)
                continue
            subprocess.run([sys.executable, "-W", "ignore", "scripts/run_master.py", "--year", str(YEAR), "--round",
                            str(c["round"]), "--driver", c["driver"], "--lap", str(c["lap_used"]), "--model",
                            "claude-opus-5-5", "--checker-model", "claude-sonnet-5-5", "--revisions", "1"],
                           cwd=PROJECT_ROOT, check=False)
        if out.exists():
            last = _cost(out)
            spent += last
            print(f"CARD {c['race']} {c['driver']}: ${last:.2f}, total ${spent:.2f}", flush=True)
        else:
            print(f"CARD FAILED {c['race']} {c['driver']}", flush=True)
    print(f"CARDS DONE total ${spent:.2f}", flush=True)


def cleanup() -> None:
    out = T / "agent_inputs"
    out.mkdir(exist_ok=True)
    for pat in FILES:
        for f in D.glob(pat):
            shutil.move(str(f), out / f.name)
    print("moved to", out)


if __name__ == "__main__":
    {"prepare": prepare, "check": check, "run": run, "cleanup": cleanup}[sys.argv[1]]()

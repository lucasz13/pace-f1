"""Decision explorer data: one JSON per race from the locked verdicts (D-104).

    python scripts/build_explorer.py --year 2024 [--review-dir artifacts/review/2024] [--out site]

The explorer (`site/index.html`) is static: it reads `data/<year>/season.json` and
`data/<year>/r<rr>.json`, so the same folder serves as a Hugging Face Space and
opens from any web server. Per race it holds every driver's stints (compound per
lap, pit laps, finishing order) and every reviewed decision point: the locked
verdict, the options the simulator scored with their expected points, the state
at the call, and the agent's card where one was written. Nothing here needs an
API key or the simulator; it is a view of what the review produced.

The state at a non-candidate point is read from the lap table as the pit wall
saw it (`realstate.pit_wall_view`, cars in the pit lane placed where they rejoin)
with the race's median observed stop cost so far; candidates carry the exact
state of their review card.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT, SILVER_DIR

DEFAULT_PIT_LOSS_S = 22.0
ORDER = ["best", "fine", "alternative", "mistake", "blunder", "abstained"]


def _num(x, nd=2):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if np.isfinite(v) else None


def options_of(arms: pd.DataFrame) -> tuple[list[dict], str | None]:
    """The options table of a point: the snapshot model's own-plan run, full stage if any."""
    for stage in ("full", "screen"):
        g = arms[(arms.stage == stage) & (arms.model == "snapshot") & (arms.continuation == "own")]
        if g.empty:
            g = arms[arms.stage == stage]
        if len(g) and isinstance(g.table.iat[0], str):
            tab = json.loads(g.table.iat[0])
            return ([{"action": t["action"], "plan": t.get("note"), "points": _num(t.get("points")),
                      "position": _num(t.get("positions"), 1), "team": bool(t.get("is_real"))} for t in tab],
                    f"{stage} review, snapshot model, team's own later plan")
    return [], None


def light_state(view: pd.DataFrame, driver: str) -> dict | None:
    v = view[view.lap_end_session_s.notna()].reset_index(drop=True)
    if driver not in set(v.driver_id):
        return None
    i = int(v.index[v.driver_id == driver][0])
    t = v.lap_end_session_s
    r = v.iloc[i]
    return {"position": i + 1, "compound": r.compound, "tyre_age": _num(r.tyre_life, 0),
            "gap_ahead_s": _num(t.iat[i] - t.iat[i - 1], 1) if i > 0 else None,
            "gap_behind_s": _num(t.iat[i + 1] - t.iat[i], 1) if i + 1 < len(v) else None,
            "in_pit_lane": bool(r.in_pit)}


def agent_cards(year: int) -> dict[tuple, dict]:
    out = {}
    d = ARTIFACT_DIR / "agents" / "master" / str(year)
    for f in sorted(d.glob("*.json")):
        if f.stem.endswith(("_ask", "_v1")):
            continue
        run = json.loads(f.read_text(encoding="utf-8"))
        c, card = run.get("case") or {}, (run.get("master") or {}).get("card")
        if not card or "round" not in c:
            continue
        out[(int(c["round"]), c["driver"], int(c["lap"]))] = {
            **{k: card.get(k) for k in ("headline", "grade", "situation", "why", "alternatives", "context",
                                        "expert_note")},
            "checker": ((run.get("checker") or {}).get("check") or {}).get("decision"),
            "agent_version": (run.get("agent_version") or {}).get("id")}
    return out


def build(year: int, review_dir: Path, out: Path) -> dict:
    from pace_f1.review.realstate import _race_laps, pit_wall_view
    from pace_f1.review.snapshot_pace import observed_pit_losses

    V = pd.read_json(review_dir / "verdicts.jsonl", lines=True)
    sess = pd.read_parquet(SILVER_DIR / "sessions.parquet").query("session_id == 'R' and year == @year")
    names = dict(zip(sess["round"], sess.event_name))
    agents = agent_cards(year)
    season = {"year": year, "review_version": str(V.review_version.iat[0]), "races": []}
    (out / "data" / str(year)).mkdir(parents=True, exist_ok=True)
    for rnd, vr in V.groupby("round"):
        rnd = int(rnd)
        arms = {src: pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["driver_id", "lap"])
                for src, f in (("main", review_dir / f"arms_R{rnd:02d}.parquet"),
                               ("inc", review_dir / f"arms_inc_R{rnd:02d}.parquet"))}
        cards = {}
        for f in (review_dir / "cards").glob(f"{year}_{rnd}_*.json"):
            _, _, drv, lap = f.stem.split("_")[:4]      # <year>_<round>_<driver>_<lap>
            cards[(drv, int(lap))] = json.loads(f.read_text(encoding="utf-8"))
        L = _race_laps(year, rnd)
        total = int(L.lap_number.max())
        last = L.sort_values("lap_number").groupby("driver_id").tail(1)
        finish = last.sort_values(["lap_number", "position"], ascending=[False, True]).driver_id.tolist()
        drivers = []
        for drv in finish:
            g = L[L.driver_id == drv].sort_values("lap_number")
            drivers.append({"id": drv, "laps": g.lap_number.astype(int).tolist(),
                            "compound": [str(c)[0] if isinstance(c, str) and c else "?" for c in g.compound],
                            "pits": g.lap_number[g.pit_in.fillna(False).astype(bool)].astype(int).tolist(),
                            "finish": _num(g.position.iat[-1], 0)})
        views = {}
        points = []
        for r in vr.sort_values(["lap", "driver_id"]).itertuples():
            drv, lap = r.driver_id, int(r.lap)
            A = arms["inc" if getattr(r, "src", "main") == "inc" else "main"]
            a = A[(A.driver_id == drv) & (A.lap == lap)]
            opts, basis = options_of(a)
            card = cards.get((drv, lap))
            if card:
                st = {k: card["state"].get(k) for k in ("position", "gap_ahead_s", "gap_behind_s", "compound",
                                                        "tyre_age", "stops_so_far", "new_sets_left", "pit_loss_s",
                                                        "rejoin_green", "flag")}
            else:
                if lap not in views:
                    loss = observed_pit_losses(year, rnd, lap - 1)
                    views[lap] = pit_wall_view(year, rnd, lap - 1,
                                               float(np.median(loss)) if len(loss) else DEFAULT_PIT_LOSS_S)
                st = light_state(views[lap], drv)
            points.append({
                "driver": drv, "lap": lap, "src": getattr(r, "src", "main"), "episode": r.episode,
                "reasons": r.reasons, "grade": r.grade, "team_call": r.team_call,
                "simulator_call": r.simulator_call, "loss_points": _num(r.robust_loss_points),
                "loss_positions": _num(r.robust_loss_positions), "e": _num(r.e_robust, 3),
                "flagged": bool(r.flagged), "abstain_reason": r.abstain_reason, "stage": r.stage,
                "model_versions": int(r.n_arms) if pd.notna(r.n_arms) else None,
                "state": st, "exact_state": bool(card), "options": opts, "options_basis": basis,
                "why": ((card or {}).get("view") or {}).get("why"), "agent": agents.get((rnd, drv, lap))})
        race = {"year": year, "round": rnd, "event": names.get(rnd, f"Round {rnd}"), "total_laps": total,
                "drivers": drivers, "points": points}
        (out / "data" / str(year) / f"r{rnd:02d}.json").write_text(
            json.dumps(race, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        cnt = vr.grade.value_counts().to_dict()
        season["races"].append({"round": rnd, "event": race["event"], "points": len(points),
                                "grades": {g: int(cnt.get(g, 0)) for g in ORDER},
                                "flagged": int(vr.flagged.sum()),
                                "agent_cards": sum(p["agent"] is not None for p in points),
                                "expert_notes": sum(bool((p["agent"] or {}).get("expert_note")) for p in points)})
        print(f"  R{rnd:02d} {race['event']}: {len(points)} points", flush=True)
    (out / "data" / str(year) / "season.json").write_text(json.dumps(season, ensure_ascii=False, indent=1),
                                                         encoding="utf-8")
    return season


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--review-dir", default=None)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "site"))
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    rd = Path(a.review_dir) if a.review_dir else ARTIFACT_DIR / "review" / str(a.year)
    s = build(a.year, rd, Path(a.out))
    years = sorted({int(p.name) for p in (Path(a.out) / "data").iterdir() if p.is_dir() and p.name.isdigit()})
    (Path(a.out) / "data" / "index.json").write_text(json.dumps({"years": years}), encoding="utf-8")
    print(f"{len(s['races'])} races -> {a.out}/data/{a.year}")


if __name__ == "__main__":
    main()

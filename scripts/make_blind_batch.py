"""A blind author-review batch (plan §3 V2, §3.1; protocol D-71/D-73).

    python scripts/make_blind_batch.py --year 2024 --batch 2 [--informative 15] [--audit 10] [--repeats 0]
    python scripts/make_blind_batch.py --year 2024 --batch 1b --remaining-of 1 --export docs/<answers>.json

A new batch never reuses a case from an earlier batch of the season. With
--remaining-of, the batch is the earlier batch's unanswered items instead (no
repeats, nothing already judged, nothing now excluded by D-82), rebuilt with the
current fact sheets; audit items keep their original inclusion probability.
Repeats are off by default (author's choice, 2026-10-16).
With --recheck, the batch is the eval cases marked `field_inlap` (D-100): answered
while the blind field showed a car on its in-lap still on old tyres, rebuilt with
the corrected field. The reveal adds the earlier answer and the review version.
With --research, each item also carries that Markdown section (online research), so
its labels are research-assisted, not independent.

The queue mixes:
* an informative slice: the season's flags (δ = 1, q = 0.1; D-109), the largest robust
  losses, and the largest incident-point losses, without screened points (D-82);
* a random audit slice from all other masked decision points but penalty stops, uniform, with its
  inclusion probability recorded, so precision can be estimated without the
  informative slice's selection bias;
* one planted blunder: a real state where the team's call was the simulator's
  best, shown with a call the simulator rates ≥ 3 points worse (annotator recall);
* optional repeats of informative items, later in the queue (intra-rater agreement).

Each item shows what the pit wall knew at the call (real names: the review hides
the model, not the race). The model's view (simulator call, loss, e-value,
grade) is revealed only after a verdict is saved. Known cases are masked
throughout (D-71). Writes docs/annotation/blind_<year>_batch<k>.html, and the
key (item kinds, sampling probabilities) to artifacts/review/<year>/blind/,
which is never shown in the page.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from pace_f1.review.known import mask_known
from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT

PLANT_GAP = 3.0


def _load(d, pat):
    xs = [x for x in (pd.read_parquet(f) for f in sorted(d.glob(pat))) if len(x)]
    return mask_known(pd.concat(xs, ignore_index=True)) if xs else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--batch", default="1")
    ap.add_argument("--repeats", type=int, default=0)
    ap.add_argument("--remaining-of", default=None, help="rebuild an earlier batch's unanswered items")
    ap.add_argument("--export", default=None, help="the author's answers to that batch")
    ap.add_argument("--recheck", action="store_true", help="rebuild the eval cases marked field_inlap (D-100)")
    ap.add_argument("--items", default=None,
                    help="rebuild chosen items: round:DRIVER:lap:src=EARLIER_ID,... with --export of that batch")
    ap.add_argument("--informative", type=int, default=15)
    ap.add_argument("--max-per-race", type=int, default=None,
                    help="at most this many informative items from one race (a small batch spread over races)")
    ap.add_argument("--audit", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--research", default=None, help="Markdown with one '## <item id>' section per item, shown under each sheet")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    from pace_f1.agents.factsheet import build
    from pace_f1.review.card import grade, losing_share, model_view, state_summary
    from pace_f1.review.oracle import race_context
    from pace_f1.review.points import decision_points
    from pace_f1.review.policy import load_policy

    import zlib
    rng = np.random.default_rng(a.seed * 100 + zlib.crc32(str(a.batch).encode()) % 1000)
    d = ARTIFACT_DIR / "review" / str(a.year)
    arms, arms_inc = _load(d, "arms_R*.parquet"), _load(d, "arms_inc_R*.parquet")
    summ = json.loads((d / "summary_dev.json").read_text())
    from pace_f1.review.race import REVIEW_VERSION
    if summ.get("review_version") != REVIEW_VERSION and not a.recheck:
        raise RuntimeError("blind-batch source predates D-85 tyre rules; rebuild the review first")
    flags = [tuple(k) for k in summ["by_delta"]["1.0"].get("flagged_q0.1", [])]
    blunders = {tuple(k) for k in summ["by_delta"]["2.0"].get("flagged_q0.1", [])}
    key = ["round", "driver_id", "lap"]

    def robust(A):
        f = A[A.stage == "full"]
        return f.groupby(key).loss_points.min().sort_values(ascending=False)

    rob, rob_inc = robust(arms), robust(arms_inc)
    conf = _load(d, "confirm_R*.parquet")
    if len(conf):
        rob.update(conf.groupby(key).loss_points.min())
        rob = rob.sort_values(ascending=False)
    kd = d / "blind"
    used = set()                                   # every case already put to the author this season
    for f in kd.glob("batch*_key.json"):
        if f.name == f"batch{a.batch}_key.json":   # a rebuild of this batch keeps its cases
            continue
        used |= {(r["round"], r["driver_id"], r["lap"]) for r in json.loads(f.read_text())["items"]}
    rob = rob[[k not in used for k in rob.index]]
    rob_inc = rob_inc[[k not in used for k in rob_inc.index]]
    all_flags = set(flags)                         # for the reveal, whatever the batch
    flags = [k for k in flags if k not in used]
    n_inc = min(3, len(rob_inc))
    info = [("main", k) for k in flags]
    info += [("inc", k) for k in rob_inc.index[:n_inc]]
    from collections import Counter
    per_race = Counter(int(k[0]) for _, k in info)
    for k in rob.index:
        if len(info) >= a.informative:
            break
        if a.max_per_race and per_race[int(k[0])] >= a.max_per_race:
            continue
        if ("main", k) not in info:
            info.append(("main", k))
            per_race[int(k[0])] += 1
    # not strategy (D-82): penalty-serving stops, and points a screen withholds
    from pace_f1.review.constraints import penalty_laps, withheld
    def strategic(k):
        return k[2] not in penalty_laps(a.year, int(k[0])).get(k[1], set()) and not withheld(a.year, *k)
    info = [(s_, k) for s_, k in info if strategic(k)]
    done = {k for _, k in info}
    pool = [k for k in arms[(arms.stage == "screen") & (arms.model != "abstain")].groupby(key).size().index
            if k not in done and k not in used and k[2] not in penalty_laps(a.year, int(k[0])).get(k[1], set())]
    audit = [("main", pool[i]) for i in rng.choice(len(pool), a.audit, replace=False)]
    p_audit = a.audit / len(pool)
    # planted: a screened point where the team's call was best and some legal alternative is >= 3 points worse
    scr = arms[(arms.stage == "screen") & (arms.loss_points.fillna(0) <= 0)]
    plant = None
    for i in rng.permutation(len(scr)):
        r = scr.iloc[i]
        k = (int(r["round"]), r.driver_id, int(r.lap))
        if k in done or k in used or ("main", k) in audit:
            continue
        tab = json.loads(r.table)
        real = next((t for t in tab if t["is_real"]), None)
        worse = [t for t in tab if real and t["action"] != real["action"] and real["points"] - t["points"] >= PLANT_GAP]
        if worse:
            plant = (k, min(worse, key=lambda t: t["points"])["action"], real["action"])
            break
    items = [{"kind": "informative", "src": s, "k": k} for s, k in info]
    items += [{"kind": "audit", "src": s, "k": k} for s, k in audit]
    if plant:
        items.append({"kind": "planted", "src": "main", "k": plant[0], "shown": plant[1], "real": plant[2]})
    order = list(rng.permutation(len(items)))
    queue = [items[i] for i in order]
    reps = [items[i] for i in rng.choice(len(info), min(a.repeats, len(info)), replace=False)]
    for r in reps:                               # repeats in the last third, after their originals
        j = max(queue.index(r) + 5, int(len(queue) * 0.7))
        queue.insert(min(j, len(queue)), {**r, "kind": "repeat", "of": f"{r['k']}"})

    if a.remaining_of:
        old = json.loads((kd / f"batch{a.remaining_of}_key.json").read_text())
        ans = json.loads(Path(a.export).read_text(encoding="utf-8"))["answers"] if a.export else {}
        judged = {(r["round"], r["driver_id"], r["lap"]) for r in old["items"]
                  if (ans.get(r["id"]) or {}).get("verdict")}
        queue, seen = [], set()
        for r in old["items"]:
            k = (r["round"], r["driver_id"], r["lap"])
            if r["kind"] == "repeat" or k in judged or k in seen or (ans.get(r["id"]) or {}).get("verdict"):
                continue
            if r["kind"] != "planted" and not strategic(k):
                print(f"  dropped {r['id']} {k}: not strategy now (D-82)", flush=True)
                continue
            seen.add(k)
            queue.append({"kind": r["kind"], "src": r["src"], "k": k, "orig": r["id"],
                          "p_audit": r.get("p_audit")})
        p_audit, pool = old["p_audit"], [None] * old["audit_pool"]

    earlier = {}
    if a.recheck:                                  # eval cases answered on the old in-lap field (D-100)
        ev = [json.loads(x) for x in (PROJECT_ROOT / "data" / "eval" / f"pace_eval_{a.year}_dev.jsonl")
              .read_text(encoding="utf-8").splitlines() if x.strip()]
        queue = [{"kind": r["kind"], "src": r["src"], "k": (r["round"], r["driver"], r["lap"]),
                  "orig": r["case_id"], "p_audit": r["p_audit"]} for r in ev if r.get("field_inlap")]
        queue = [queue[i] for i in rng.permutation(len(queue))]
        earlier = {r["case_id"]: {"verdict": r["author_verdict"], "call": r["author_call"],
                                  "conf": r["confidence"], "notes": r["notes"]} for r in ev if r.get("field_inlap")}
        p_audit, pool = None, []

    if a.items:                                    # chosen items answered on a wrong state (D-116), rebuilt
        exp = json.loads(Path(a.export).read_text(encoding="utf-8"))
        ob = exp["batch"].rsplit("_b", 1)[-1]
        okey = {r["id"]: r for r in json.loads((kd / f"batch{ob}_key.json").read_text())["items"]}
        queue = []
        for spec in a.items.split(","):
            pt, orig = spec.split("=")
            rnd, drv, lap, src = pt.split(":")
            queue.append({"kind": okey[orig]["kind"], "src": src, "k": (int(rnd), drv, int(lap)),
                          "orig": orig, "p_audit": None})
        origs = {q["orig"] for q in queue}
        earlier = {o: {"verdict": v["verdict"], "call": v["call"], "conf": v["conf"], "notes": v["notes"]}
                   for o, v in exp["answers"].items() if o in origs}
        p_audit, pool = None, []

    import re
    research = {}                                  # online research per item (research-assisted labels)
    docs = [Path(a.research)] if a.research else []
    if a.recheck:                                  # an earlier item keeps the research it was answered with
        docs += sorted((PROJECT_ROOT / "docs" / "annotation").glob(f"blind_{a.year}_batch*_research.md"))
    for rf in docs:
        doc = rf.read_text(encoding="utf-8")
        for m in re.finditer(r"^## (\S+)[^\n]*\n(.*?)(?=^## |\Z)", doc, re.S | re.M):
            research[m.group(1)] = m.group(2).strip().removesuffix("---").strip()
    policy = load_policy(a.year)
    ctxs, pts = {}, {}
    out_items, key_rows = [], []
    for n, it in enumerate(queue, 1):
        rnd, drv, lap = it["k"]
        if rnd not in ctxs:
            ctxs[rnd] = race_context(a.year, rnd, policy)
            ctx = ctxs[rnd]
            pts[rnd] = {(p.driver_id, p.lap, bool(p.flag is not None and p.flag.kind == "INCIDENT")): p
                        for p in decision_points(a.year, rnd, ctx.real, ctx.ids, ctx.race.total_laps, incidents=True)}
            base = {(p.driver_id, p.lap): p for p in decision_points(a.year, rnd, ctx.real, ctx.ids, ctx.race.total_laps)}
            pts[rnd].update({(dd, ll, False): p for (dd, ll), p in base.items()})
        ctx = ctxs[rnd]
        p = pts[rnd].get((drv, lap, it["src"] == "inc"))
        A = (arms_inc if it["src"] == "inc" else arms)
        g = A[(A["round"] == rnd) & (A.driver_id == drv) & (A.lap == lap)]
        if p is None or g.empty:
            print(f"  skipped {it['k']}: point not found", flush=True)
            continue
        use = g[g.stage == "full"] if (g.stage == "full").any() else g[g.stage == "screen"]
        actual = it.get("shown", use.actual.iat[0])
        card = {"key": p.key, "state": state_summary(ctx, p), "actual": actual,
                "arms": use[["model", "continuation", "selected", "loss_points"]].to_dict("records")}
        fs = build(a.year, rnd, card, with_sim=False, anon=False)
        loss_pts, loss_pos = float(use.loss_points.min()), float(use.loss_positions.min())
        flagged = (rnd, drv, lap) in all_flags
        level = 2 if (rnd, drv, lap) in blunders else int(flagged)
        reveal = {"simulator_call": use.selected.mode().iat[0], "team_call": use.actual.iat[0],
                  "robust_loss_points": round(loss_pts, 2), "robust_loss_positions": round(loss_pos, 2),
                  "arms": len(use), "stage": "full review" if (g.stage == "full").any() else "screen only",
                  "e_min": float(use.e.min()), "flagged": flagged,
                  "grade": grade(loss_pts, loss_pos, level,
                                 losing_share(list(zip(use.loss_points, use.loss_positions))))}
        view = model_view(ctx, p, g)
        reveal["view"] = view
        if "abstained" in view:
            reveal.update(simulator_call="none (abstained)", grade="abstained")
        if it.get("orig") in earlier:
            reveal.update(earlier={"id": it["orig"], **earlier[it["orig"]]}, review_version=summ.get("review_version"))
        if it["kind"] == "planted":
            reveal = {"planted": True, "shown_call": it["shown"], "team_call": it["real"],
                      "note": f"The team really chose {it['real']}; the simulator rates the shown call "
                              f"≥ {PLANT_GAP:.0f} points worse."}
        iid = f"B{a.batch}-{n:02d}"
        out_items.append({"id": iid, "event": ctx.event_name, "driver": drv, "lap": lap,
                          "team": "+".join(ctx.team_of(drv)), "sheet": fs.text,
                          "research": research.get(iid) or research.get(it.get("orig")),
                          "reveal": base64.b64encode(json.dumps(reveal).encode()).decode()})
        key_rows.append({"id": iid, "kind": it["kind"], "src": it["src"], "round": rnd, "driver_id": drv, "lap": lap,
                         "repeat_of": it.get("of"), "orig_id": it.get("orig"),
                         "p_audit": (it.get("p_audit") or p_audit) if it["kind"] == "audit" else None})
        print(f"  {iid} ready", flush=True)

    kd.mkdir(exist_ok=True)
    (kd / f"batch{a.batch}_key.json").write_text(json.dumps({"seed": a.seed, "audit_pool": len(pool),
                                                              "p_audit": p_audit, "items": key_rows}, indent=1))
    tpl = (PROJECT_ROOT / "scripts" / "blind_batch_template.html").read_text(encoding="utf-8")
    html = (tpl.replace("__TITLE__", f"Blind Review {a.year} B{a.batch}")
               .replace("__KEY__", f"pace_v5_blind_{a.year}_b{a.batch}")
               .replace("__ITEMS__", json.dumps(out_items).replace("</", "<\\/")))
    f = PROJECT_ROOT / "docs" / "annotation" / f"blind_{a.year}_batch{a.batch}.html"
    f.write_text(html, encoding="utf-8")
    print(f"{len(out_items)} items -> {f}")


if __name__ == "__main__":
    sys.exit(main())

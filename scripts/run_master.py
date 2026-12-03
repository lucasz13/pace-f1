"""Run the master review agent on decision points (D-91, D-96).

    python scripts/run_master.py --case B2-08                 # one eval case
    python scripts/run_master.py --eval data/eval/pace_eval_2024_dev.jsonl --limit 5
    python scripts/run_master.py --year 2024 --round 18 --driver LEC --lap 30

The master runs as headless Claude Code with the `pace-f1` plugin (skills) and a
PACE tool server pinned to the race, plus a `race-researcher` helper for the
web. It returns the review card. A checker on a different model then reads the
card next to the tool facts and approves it or lists the problems. Requires the
verdicts to be locked (`python -m pace_f1.agent.verdict --year 2024`) and the
`agent` extra. Results go to artifacts/agents/master/<year>/.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT

PLUGIN = PROJECT_ROOT / "plugin" / "pace-f1"
OUT = ARTIFACT_DIR / "agents" / "master"
SANDBOX = ARTIFACT_DIR / "agents" / "sandbox_master"

CARD_SCHEMA = {
    "type": "object",
    "required": ["headline", "grade", "situation", "why", "alternatives", "expert_note", "sources"],
    "properties": {
        "headline": {"type": "string"},
        "grade": {"type": "string", "enum": ["best", "fine", "alternative", "mistake", "blunder", "abstained"]},
        "situation": {"type": "string"},
        "why": {"type": "string"},
        "alternatives": {"type": "array", "items": {"type": "object", "required": ["action", "plan"],
                                                    "properties": {"action": {"type": "string"},
                                                                   "plan": {"type": "string"},
                                                                   "note": {"type": "string"}}}},
        "context": {"type": ["string", "null"]},
        "expert_note": {"type": ["string", "null"]},
        "sources": {"type": "array", "items": {"type": "string"}},
    },
}

CHECK_SCHEMA = {
    "type": "object", "required": ["decision", "issues"],
    "properties": {"decision": {"type": "string", "enum": ["approve", "revise"]},
                   "issues": {"type": "array", "items": {"type": "object", "required": ["claim", "problem"],
                                                          "properties": {"claim": {"type": "string"},
                                                                         "problem": {"type": "string"}}}}},
}

# Specialist helpers (D-106). Each gets one narrow job and its own context, runs in
# parallel with the others, and returns a short report. Two scouts read the race
# data at decision time; two researchers read the web after the grade is locked.
# The master reads get_decision and simulate itself: the grade's evidence is never
# relayed through a summary.
HELPERS = {
    "rival-scout": {
        "description": "Reads the running order around one car at one lap, at decision time: who is close, "
                       "on what tyres and age, who just stopped, who could undercut or cover. Use at the start "
                       "of every review.",
        "prompt": ("You scout the cars around one Formula 1 car at the start of one lap, using only the pace "
                   "tools (decision-time data; they refuse later laps). Call race_timeline for that lap and, if "
                   "useful, get_decision. Report in at most 150 words, numbers copied exactly from the tools: "
                   "the cars within about 5 s ahead and behind, each with gap, compound and tyre age; cars in "
                   "the pit lane; who stopped in the last 3 laps; which car could undercut the reviewed car or "
                   "is likely to cover it; whether the reviewed car is in a train. No opinion on the call."),
        "tools": ["mcp__pace__race_timeline", "mcp__pace__get_decision"],
        "model": "sonnet",
    },
    "tyre-scout": {
        "description": "Reads one car's tyre situation at one lap, at decision time: new and used sets left, "
                       "how worn the current set is, how long each compound can run. Use at the start of every "
                       "review.",
        "prompt": ("You scout one Formula 1 car's tyres at the start of one lap, using only the pace tools "
                   "(decision-time data). Call tyre_inventory and circuit_card, and read view.wear_s_per_lap, "
                   "view.current_tyre and view.supported_stint_laps from simulate. Report in at most 150 words, "
                   "numbers copied exactly: sets left by compound (new, and verified used), the current set's "
                   "compound, age and loss against a new set, the longest stint the data supports per "
                   "compound, laps to go, and whether each option can reach the end in one more stint. No "
                   "opinion on the call."),
        "tools": ["mcp__pace__tyre_inventory", "mcp__pace__circuit_card", "mcp__pace__simulate"],
        "model": "sonnet",
    },
    "race-researcher": {
        "description": "Finds what happened and what was said about one Formula 1 pit call after the race: "
                       "the next stop, the result, team and driver quotes, radio. Post-race only.",
        "prompt": ("Research one real Formula 1 pit-wall call from race reports, live blogs, team press "
                   "releases, radio transcripts and Pirelli recaps. Report: (1) what actually happened next "
                   "(next stop lap and tyre, result); (2) what the team, driver or pundits said about this call, "
                   "with short quotes and the source URL. Report only what sources say; mark your own "
                   "inference. If nothing specific is found, say so. Keep it under 250 words."),
        "tools": ["WebSearch", "WebFetch"],
        "model": "sonnet",
    },
    "hidden-info-researcher": {
        "description": "Looks for what the timing data cannot show about one Formula 1 pit call: damage, tyre "
                       "or engine problems, penalties, a plan built around a safety car, a forced call. "
                       "Post-race only.",
        "prompt": ("Search race reports, stewards' documents, team debriefs and radio transcripts for anything "
                   "about one real Formula 1 pit call that timing data cannot show: car damage, tyre or engine "
                   "problems, a penalty to serve, a team order, a plan built around a safety car, a call forced "
                   "by a problem. Give the source URL for each finding. Report only what sources say. If you "
                   "find nothing, say so plainly. Keep it under 200 words."),
        "tools": ["WebSearch", "WebFetch"],
        "model": "sonnet",
    },
}
RESEARCHER = HELPERS                     # earlier name, kept for scripts that import it

CHECKER = ("You check a review card about a Formula 1 pit call against the tool results it was built from. "
           "List every claim in the card that the facts contradict or do not support: positions, gaps, "
           "tyres, laps, sets, the grade (which must equal the locked grade exactly), and any statement "
           "that the team made a mistake when the grade is not 'mistake' or 'blunder'. Statements about how "
           "the simulator works must match simulate.method. Statements marked as research or hindsight "
           "context need not appear in the tool results. Approve only if nothing is "
           "contradicted.")


def _claude() -> str:
    exe = shutil.which("claude")
    if exe is None:
        sys.exit("claude CLI not found on PATH")
    return exe


def run_master(year: int, rnd: int, driver: str, lap: int, model: str, timeout_s: float,
               issues: list[dict] | None = None, question: str | None = None,
               packs: list[Path] | tuple = (), helpers: bool = True) -> dict:
    """One master run. `helpers=False` is the single-agent ablation: no sub-agents, no web."""
    SANDBOX.mkdir(parents=True, exist_ok=True)
    mcp = SANDBOX / f"mcp_{year}_{rnd}_L{lap}.json"
    mcp.write_text(json.dumps({"mcpServers": {"pace": {
        "command": sys.executable,
        "args": ["-m", "pace_f1.agent.mcp_server", "--year", str(year), "--round", str(rnd),
                 "--max-lap", str(lap)],
        "cwd": str(PROJECT_ROOT)}}}), encoding="utf-8")
    system = (PROJECT_ROOT / "src" / "pace_f1" / "agent" / "prompts" / "master.md").read_text(encoding="utf-8")
    task = (f"Review the call by {driver} at lap {lap} of the {year} race, round {rnd}. "
            f"Use year={year}, round={rnd} in every pace tool call. Post-race review.")
    if issues:
        task += ("\n\nA checker read an earlier card for this call next to the tool results and found these "
                 "problems. Check each against the tools; fix or drop every claim the tools do not support:\n"
                 + "\n".join(f"- {i['claim']}: {i['problem']}" for i in issues))
    if question:
        task += ("\n\nAn expert reviewer, who judged this call blind from what the pit wall knew, challenges the "
                 "review: " + question.strip() + "\nWeigh the challenge with the tools and, if useful, research. "
                 "Answer it in the card's why and context. The grade stays the locked grade; if the challenge "
                 "shows something the simulator cannot represent, say what in expert_note.")
    cmd = [_claude(), "-p", "--model", model, "--output-format", "json", "--no-session-persistence",
           "--setting-sources", "", "--system-prompt", system, "--plugin-dir", str(PLUGIN),
           "--mcp-config", str(mcp), "--strict-mcp-config",
           *(["--agents", json.dumps(HELPERS)] if helpers else []),
           "--allowedTools", "mcp__pace__*", "Skill",
           *(["Agent", "Task", "WebSearch", "WebFetch"] if helpers else []),
           "--json-schema", json.dumps(CARD_SCHEMA)]
    if not helpers:
        i = cmd.index("--system-prompt") + 1
        cmd[i] += ("\n\nIn this run you have no helpers and no web access: gather everything with the pace "
                   "tools yourself, and leave post-race research out of the card.")
    for p in packs:                      # skill packs load beside the core plugin (D-104)
        cmd[cmd.index("--mcp-config"):cmd.index("--mcp-config")] = ["--plugin-dir", str(Path(p).resolve())]
    t = time.time()
    from pace_f1.agents.llm import api_env
    r = subprocess.run(cmd, input=task, capture_output=True, text=True, encoding="utf-8",
                       cwd=SANDBOX, timeout=timeout_s, env=api_env())
    try:
        d = json.loads(r.stdout)
    except json.JSONDecodeError:
        return {"error": (r.stderr or r.stdout)[-800:], "seconds": round(time.time() - t, 1)}
    return {"card": d.get("structured_output"), "error": None if d.get("structured_output") else str(d.get("result"))[:800],
            "cost_usd": d.get("total_cost_usd"), "turns": d.get("num_turns"), "seconds": round(time.time() - t, 1)}


def run_checker(year: int, rnd: int, driver: str, lap: int, card: dict, model: str,
                question: str | None = None) -> dict:
    from pace_f1.agent import tools
    from pace_f1.agents.llm import ClaudeCLI

    s = tools.Session(year, rnd)
    # the same tool results the master could read (not the result or expert notes)
    facts = {"get_decision": tools.get_decision(s, driver, lap), "simulate": tools.simulate(s, driver, lap),
             "tyre_inventory": tools.tyre_inventory(s, driver, lap), "circuit_card": tools.circuit_card(s),
             "race_timeline": tools.race_timeline(s, lap)}
    prompt = "TOOL RESULTS\n" + json.dumps(facts, indent=1)
    if question:                         # the card may cite the challenge it was asked to answer
        prompt += "\n\nEXPERT CHALLENGE THE CARD ANSWERS\n" + question.strip()
    prompt += "\n\nCARD\n" + json.dumps(card, indent=1)
    res = ClaudeCLI(cache=False).complete(CHECKER, prompt, CHECK_SCHEMA, model)
    return {"check": res.output, "error": res.error, "cost_usd": res.cost_usd}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=None, help="an eval case id, e.g. B2-08")
    ap.add_argument("--eval", default=str(PROJECT_ROOT / "data" / "eval" / "pace_eval_2024_dev.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--year", type=int)
    ap.add_argument("--round", type=int)
    ap.add_argument("--driver")
    ap.add_argument("--lap", type=int)
    ap.add_argument("--model", default="opus")
    ap.add_argument("--checker-model", default="sonnet")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--revisions", type=int, default=1, help="master reruns when the checker asks to revise")
    ap.add_argument("--ask", default=None, help="an expert's challenge to answer in the card; output <case>_ask.json")
    ap.add_argument("--pack", action="append", default=[], help="a skill pack folder to load beside the core (D-104)")
    ap.add_argument("--tag", default=None, help="output folder under packs/ (default: the pack names)")
    ap.add_argument("--skip-done", action="store_true", help="skip cases with an output for this agent version")
    a = ap.parse_args()
    from pace_f1.agent.packs import agent_version, validate

    packs = [Path(p) for p in a.pack]
    for p in packs:
        r = validate(p)
        if not r.ok:
            sys.exit(f"pack {p} is blocked:\n  " + "\n  ".join(r.problems))
    version = agent_version(packs, a.model, a.checker_model)
    tag = a.tag or "+".join(json.loads((p / "pace-pack.json").read_text(encoding="utf-8"))["name"] for p in packs)
    if a.driver:
        cases = [{"case_id": f"{a.year}_{a.round}_{a.driver}_{a.lap}", "year": a.year, "round": a.round,
                  "driver": a.driver, "lap": a.lap}]
    else:
        cases = [json.loads(x) for x in open(a.eval, encoding="utf-8") if x.strip()]
        cases = [c for c in cases if c["kind"] != "planted" and (a.case is None or c["case_id"] == a.case)]
        cases = cases[: a.limit] if a.limit else cases
    for c in cases:
        base = OUT / str(c["year"]) / ("packs/" + tag if tag else "")
        out = base / f"{c['case_id']}{'_ask' if a.ask else ''}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        if a.skip_done and out.exists() and (json.loads(out.read_text(encoding="utf-8")).get("agent_version")
                                             or {}).get("id") == version["id"]:
            continue
        rounds = []
        m = run_master(c["year"], c["round"], c["driver"], c["lap"], a.model, a.timeout, question=a.ask, packs=packs)
        chk = run_checker(c["year"], c["round"], c["driver"], c["lap"], m["card"], a.checker_model, a.ask) if m.get("card") else None
        for _ in range(a.revisions):
            issues = ((chk or {}).get("check") or {}).get("issues")
            if ((chk or {}).get("check") or {}).get("decision") != "revise" or not issues:
                break
            rounds.append({"master": m, "checker": chk})
            m = run_master(c["year"], c["round"], c["driver"], c["lap"], a.model, a.timeout, issues, a.ask, packs)
            chk = run_checker(c["year"], c["round"], c["driver"], c["lap"], m["card"], a.checker_model, a.ask) if m.get("card") else None
        out.write_text(json.dumps({"case": c, "agent_version": version, "ask": a.ask, "master": m, "checker": chk, "earlier": rounds}, indent=1,
                                  ensure_ascii=False), encoding="utf-8")
        print(f"{c['case_id']}: grade {((m.get('card') or {}).get('grade'))}, revisions {len(rounds)}, "
              f"check {((chk or {}).get('check') or {}).get('decision')}, {m.get('seconds')} s, "
              f"${m.get('cost_usd')}", flush=True)


if __name__ == "__main__":
    main()

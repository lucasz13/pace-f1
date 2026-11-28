"""The decision panel for one in-race call (D-78 layer 4, plan §9.3).

Arms:
* `single`: one strategist reads the fact sheet and decides;
* `panel`: specialists (incident, tyre, position, team) each report on their
  question; a box advocate and a stay advocate argue once each from the
  reports; the strategist decides, citing facts and weighing evidence, not
  seeking a compromise.

Both arms give the **agent call** (stay out, or box and for which tyre), a
confidence, a range for p = P(SC/VSC within 180 s) when an incident or yellow is
visible, and a grade of the team's call. The agent call is compared with the
simulator call in the study; it never moves the statistical flag.

Guards (§9.6): every agent sees the fact sheet only (anonymised, no outcome);
cited fact ids are checked against the sheet, and numbers in the rationale
that the sheet does not contain are counted as unverifiable. No agent predicts
a neutralisation without a visible incident (D-70): the incident analyst runs
only when a yellow or a telemetry incident is on the sheet.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from pace_f1.agents.factsheet import FactSheet
from pace_f1.agents.llm import Adapter, LLMResult

GRADES = ["best", "fine", "alternative", "mistake", "blunder"]
MODELS = {"specialist": "haiku", "advocate": "sonnet", "strategist": "sonnet"}

COMMON = """You are on a post-race review panel for a Formula 1 team's in-race pit-stop decisions.
You read a fact sheet of tool outputs about one decision moment. Rules:
- Every number you state must come from the fact sheet. Cite fact ids in square brackets, e.g. [S2].
- You do not know how the race ended. Judge the decision with what was known at the time.
- Do not predict a safety car from nothing. A neutralisation is likely only if the sheet shows a visible
  incident or a yellow flag; then weigh how serious it looks.
- Be brief and concrete. Output only the requested JSON."""

ROLES = {
    "incident": "You are the INCIDENT ANALYST. Question: will this incident bring a SC, VSC or red flag "
                "within about 3 minutes? Weigh what the sheet shows (stopped or moving, where, how many cars, "
                "yellow shown) against the data hazard. Give a range for that probability.",
    "tyre": "You are the TYRE ANALYST. Question: if OUR CAR boxes now, which compound should it take, given "
            "laps to go, tyres left, its current tyre age and a possible restart behind a safety car? And is "
            "the current tyre near the end of its useful life?",
    "position": "You are the POSITION ANALYST. Question: what does a stop now cost or gain in track position: "
                "the rejoin slot, traffic, and whether cars around us threaten an undercut or overcut?",
    "team": "You are the TEAM ANALYST. Question: how does the TEAMMATE affect this call (double-stack risk, "
            "covering, team result)?",
}

SPECIALIST_SCHEMA = {
    "type": "object", "required": ["finding", "leans", "cited"],
    "properties": {
        "finding": {"type": "string", "description": "at most 80 words"},
        "leans": {"type": "string", "enum": ["BOX", "STAY", "NEUTRAL"]},
        "compound_if_box": {"type": ["string", "null"], "enum": ["SOFT", "MEDIUM", "HARD", None]},
        "p_low": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
        "p_high": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
        "cited": {"type": "array", "items": {"type": "string"}},
    },
}
ADVOCATE_SCHEMA = {
    "type": "object", "required": ["argument", "cited", "strongest_counterpoint"],
    "properties": {
        "argument": {"type": "string", "description": "at most 120 words"},
        "compound_if_box": {"type": ["string", "null"], "enum": ["SOFT", "MEDIUM", "HARD", None]},
        "cited": {"type": "array", "items": {"type": "string"}},
        "strongest_counterpoint": {"type": "string", "description": "the best point against you, one sentence"},
    },
}


def _strategist_schema(actions: list[str]) -> dict:
    return {
        "type": "object",
        "required": ["call", "confidence", "team_call_grade", "expected_loss_points", "rationale", "cited"],
        "properties": {
            "call": {"type": "string", "enum": actions},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1,
                           "description": "probability that your call is the best of the options"},
            "p_low": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
            "p_high": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
            "team_call_grade": {"type": "string", "enum": GRADES},
            "expected_loss_points": {"type": "number",
                                     "description": "points the team's call gives up against your call, >= 0"},
            "rationale": {"type": "string", "description": "at most 150 words"},
            "cited": {"type": "array", "items": {"type": "string"}},
        },
    }


STRATEGIST = """You are the STRATEGIST. Make the call yourself: stay out, or box and for which tyre ({actions}).
Then grade the team's real call against yours, by the championship points it gives up:
best (it is your call), fine (< 0.5 points), alternative (another legitimate strategy, no clear
evidence the team's call was worse), mistake (clearly worse, by >= 1 point on every model variant), blunder (clearly worse,
by >= 2 points on every model variant). {extra}Weigh the evidence; do not split the difference between advocates.
If an incident or yellow is visible, give your range for p = P(SC/VSC within 180 s)."""


@dataclass
class PanelResult:
    key: str
    arm: str
    with_sim: bool
    decision: dict | None
    reports: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)
    calls: list[dict] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _say(a: str) -> str:
    return "STAY" if a == "STAY" else a


def _check(out: dict, fs: FactSheet) -> dict:
    """Cited ids that the sheet lacks; numbers in the text the sheet does not contain."""
    cited = [c.strip("[] ") for c in out.get("cited", [])]
    text = " ".join(str(out.get(k, "")) for k in ("rationale", "finding", "argument"))
    cited += re.findall(r"\[([A-Z]\d+)\]", text)
    bad = sorted({c for c in cited if c not in fs.facts})
    nums = set(re.findall(r"(?<![\w\[])\d+(?:\.\d+)?", re.sub(r"\[[A-Z]\d+\]", "", text)))
    sheet = set(re.findall(r"\d+(?:\.\d+)?", fs.text))
    own = {f"{float(out[k]):.2f}" for k in ("p_low", "p_high", "expected_loss_points", "confidence")
           if isinstance(out.get(k), (int, float))}
    vals = sorted({float(x) for x in sheet})
    left = [n for n in nums if n not in sheet and not (n.isdigit() and int(n) <= 3)
            and f"{float(n):.2f}" not in own]
    # a difference or sum of two sheet numbers (to the shown precision) is derived, not invented
    tol = lambda n: 0.5 * 10 ** -len(n.split(".")[1]) if "." in n else 0.5   # noqa: E731
    derived = [n for n in left if any(abs(abs(a - b) - float(n)) <= tol(n) + 1e-9 or abs(a + b - float(n)) <= tol(n) + 1e-9
                                      for i, a in enumerate(vals) for b in vals[i:])]
    unver = sorted(set(left) - set(derived))
    return {"cited": sorted(set(cited)), "bad_citations": bad, "derived_numbers": sorted(derived),
            "unverifiable_numbers": unver}


def _log(res: LLMResult, role: str) -> dict:
    return {"role": role, "model": res.model, "usage": res.usage, "cost_usd": res.cost_usd,
            "seconds": res.seconds, "cached": res.cached, "error": res.error}


def run(fs: FactSheet, llm: Adapter, arm: str = "panel", with_sim: bool = True,
        models: dict | None = None, parallel: int = 2) -> PanelResult:
    m = MODELS | (models or {})
    out = PanelResult(fs.key, arm, with_sim, None)
    sheet = fs.text
    reports: dict[str, dict] = {}
    if arm == "panel":
        roles = [r for r in ROLES if r != "incident" or fs.p_data is not None]
        with ThreadPoolExecutor(parallel) as ex:
            res = dict(zip(roles, ex.map(lambda r: llm.complete(COMMON + "\n\n" + ROLES[r], sheet,
                                                                  SPECIALIST_SCHEMA, m["specialist"]), roles)))
        for r, x in res.items():
            out.calls.append(_log(x, r))
            if x.output:
                reports[r] = x.output
        brief = "\n".join(f"{r.upper()} ANALYST ({o['leans']}): {o['finding']}" for r, o in reports.items())
        adv = {}
        for side, ask in (("box", "Argue that OUR CAR should BOX now, and for which tyre."),
                          ("stay", "Argue that OUR CAR should STAY OUT now.")):
            x = llm.complete(COMMON + f"\n\nYou are the {side.upper()} ADVOCATE. {ask} Use the analysts' "
                             "reports and the facts; name the strongest point against you.",
                             sheet + "\n\nANALYSTS\n" + brief, ADVOCATE_SCHEMA, m["advocate"])
            out.calls.append(_log(x, f"{side}_advocate"))
            if x.output:
                adv[side] = x.output
        reports |= {f"{k}_advocate": v for k, v in adv.items()}
        prompt = (sheet + "\n\nANALYSTS\n" + brief + "\n\nADVOCATES\n"
                  + "\n".join(f"{k.upper()}: {v['argument']} (against: {v['strongest_counterpoint']})"
                              for k, v in adv.items()))
    else:
        prompt = sheet
    extra = "" if with_sim else "There is no simulator output on this sheet: reason from the facts. "
    sys_s = COMMON + "\n\n" + STRATEGIST.format(actions=", ".join(fs.actions), extra=extra)
    x = llm.complete(sys_s, prompt, _strategist_schema(fs.actions), m["strategist"])
    out.calls.append(_log(x, "strategist"))
    out.reports = reports
    if x.output is None:
        out.error = x.error
        return out
    out.decision = x.output
    out.checks = {"strategist": _check(x.output, fs)} | {r: _check(o, fs) for r, o in reports.items()}
    return out

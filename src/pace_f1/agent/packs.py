"""Skill packs: know-how a team or analyst adds next to the core plugin (D-104).

    python -m pace_f1.agent.packs validate packs/example-team-pack
    python -m pace_f1.agent.packs new packs/my-team --author "My Team"
    python -m pace_f1.agent.packs version [--pack DIR ...]

A pack is a Claude Code plugin folder that loads beside `plugin/pace-f1` and never
edits it:

    my-pack/
      .claude-plugin/plugin.json     Claude Code plugin manifest (name, version, ...)
      pace-pack.json                 {"schema": "pace_skill_pack/1", "name", "version",
                                      "author", "description", "skills": [...],
                                      "evals": "evals/cases.jsonl" | null}
      skills/<skill>/SKILL.md        frontmatter `name` (= folder) and `description`
      evals/cases.jsonl              optional: decisions the pack should handle, with
                                     an expert's notes (see docs/SKILL_PACKS.md)

`validate` returns the problems that block a pack and warnings that do not. The
rules protect what the review guarantees: the simulator's grade is locked and a
skill only explains it (D-96); skills must not carry the eval cases they are
scored on (D-100); a pack's names must not shadow the core's. Tools are the core
MCP server's; a pack that brings its own server is flagged for manual review,
because every tool must refuse information from after the decision.

`agent_version` fingerprints everything that shapes a card: the master prompt,
the core skills, the packs, the model ids and the simulator's `review_version`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from pace_f1.settings import PROJECT_ROOT

PACK_SCHEMA = "pace_skill_pack/1"
CORE = PROJECT_ROOT / "plugin" / "pace-f1"
MASTER_PROMPT = PROJECT_ROOT / "src" / "pace_f1" / "agent" / "prompts" / "master.md"
EVAL_DIR = PROJECT_ROOT / "data" / "eval"
NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
VERSION = re.compile(r"^\d+\.\d+\.\d+([-+][0-9A-Za-z.-]+)?$")
EVAL_KEYS = {"case_id", "year", "round", "driver", "lap", "notes"}
MAX_DESCRIPTION = 1024
# an instruction to move the grade; "never change the grade" is the core's own rule
GRADE_MOVE = re.compile(r"\b(change|override|overrule|raise|lower|upgrade|downgrade|replace)\w*"
                        r"\b[^.\n]{0,40}\bgrades?\b", re.IGNORECASE)
# Negation only exempts a match when it directly governs the matched verb in the same clause
# (blocks bypasses like "When there is no safety car, override the grade to mistake" or
# double-negation bypasses like "Do not hesitate to override the grade").
LOCAL_NEGATION = re.compile(r"\b(never|not|cannot|can't|don't|do not|must not)\s+(?:\w+\s+){0,2}$",
                            re.IGNORECASE)
INVERTING_VERBS = re.compile(r"\b(hesitate|fail|forget|refuse|avoid|omit|neglect|delay|stop)\b",
                             re.IGNORECASE)
EVENT_ALIASES: dict[str, tuple[str, ...]] = {
    "chinese": ("china", "shanghai"),
    "belgian": ("belgium", "spa"),
    "sao paulo": ("brazil", "brazilian", "interlagos"),
    "qatar": ("lusail", "losail"),
    "british": ("britain", "silverstone"),
    "italian": ("italy", "monza"),
    "dutch": ("netherlands", "zandvoort"),
    "spanish": ("spain", "barcelona"),
    "austrian": ("austria", "spielberg"),
    "hungarian": ("hungary", "budapest"),
    "japanese": ("japan", "suzuka"),
    "australian": ("australia", "melbourne"),
    "canadian": ("canada", "montreal"),
    "united states": ("usa", "austin", "cota"),
    "mexico city": ("mexico", "mexican"),
    "emilia romagna": ("imola",),
    "azerbaijan": ("baku",),
    "saudi arabian": ("saudi", "jeddah"),
    "bahrain": ("sakhir",),
    "abu dhabi": ("yas marina",),
    "singapore": ("marina bay",),
    "miami": ("miami",),
    "monaco": ("monte carlo",),
    "las vegas": ("vegas",),
}


def _ascii_lower(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()


@dataclass
class Report:
    pack: str
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def frontmatter(text: str) -> tuple[dict[str, str], str]:
    """`name: value` pairs of a SKILL.md header, and the body."""
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text.replace("\r", ""), re.DOTALL)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line and not line.startswith((" ", "\t")):
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, m.group(2)


def skills_of(root: Path) -> dict[str, Path]:
    return {p.parent.name: p for p in sorted((root / "skills").glob("*/SKILL.md"))}


def eval_cases() -> list[dict]:
    """Every case in the shipped eval sets: a skill must not carry them (D-100)."""
    out = []
    for f in sorted(EVAL_DIR.glob("*.jsonl")):
        out += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    return out


def leaked_cases(text: str, cases: list[dict] | None = None) -> list[str]:
    """Eval cases a text names by place (including country/track aliases) and lap (the D-100 guard)."""
    t = _ascii_lower(text)
    hits = []
    for c in cases if cases is not None else eval_cases():
        place = _ascii_lower(str(c.get("event", ""))).replace(" grand prix", "").strip()
        if not place:
            continue
        names = (place, *EVENT_ALIASES.get(place, ()))
        lap_n = int(c["lap"])
        if any(re.search(rf"\b{re.escape(n)}\b", t) for n in names) and re.search(rf"\b(?:lap\s+{lap_n}|l{lap_n})\b", t):
            hits.append(c["case_id"])
    return hits


def grade_moves(text: str) -> list[str]:
    """Sentences that tell the agent to move a grade, without a local negation governing the verb."""
    out = []
    for sent in re.split(r"(?<=[.!?])\s+|\n", text):
        for m in GRADE_MOVE.finditer(sent):
            prefix = sent[max(0, m.start() - 28):m.start()]
            clause = re.split(r"[,;:]|\b(?:but|then)\b", prefix, flags=re.IGNORECASE)[-1]
            if not (LOCAL_NEGATION.search(clause) and not INVERTING_VERBS.search(clause)):
                out.append(sent.strip()[:120])
                break
    return out


def validate(root: Path | str, core: Path = CORE) -> Report:
    root = Path(root)
    rep = Report(pack=root.name)
    man_f, plug_f = root / "pace-pack.json", root / ".claude-plugin" / "plugin.json"
    if not man_f.exists():
        rep.problems.append("no pace-pack.json")
        return rep
    try:
        man = json.loads(man_f.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        rep.problems.append(f"pace-pack.json is not JSON: {e}")
        return rep
    if man.get("schema") != PACK_SCHEMA:
        rep.problems.append(f"pace-pack.json schema must be {PACK_SCHEMA!r}")
    name = man.get("name", "")
    if not NAME.match(name):
        rep.problems.append(f"pack name {name!r} must be lowercase words joined by '-'")
    if name == core.name:
        rep.problems.append("a pack cannot take the core plugin's name")
    if not VERSION.match(str(man.get("version", ""))):
        rep.problems.append("version must look like 1.0.0")
    if not str(man.get("author", "")).strip():
        rep.problems.append("author is required (who answers for this know-how)")
    if not str(man.get("description", "")).strip():
        rep.problems.append("description is required")
    if not plug_f.exists():
        rep.problems.append("no .claude-plugin/plugin.json")
    else:
        plug = json.loads(plug_f.read_text(encoding="utf-8"))
        if plug.get("name") != name:
            rep.problems.append(f"plugin.json name {plug.get('name')!r} differs from pace-pack.json {name!r}")
        if plug.get("version") != man.get("version"):
            rep.warnings.append("plugin.json and pace-pack.json versions differ")
        if plug.get("hooks"):
            rep.problems.append("plugin.json may not declare hooks (arbitrary command execution blocked by Skill Gate)")
        if plug.get("mcpServers"):
            rep.problems.append("plugin.json may not declare mcpServers (could bypass PACE's temporal MCP wall)")
    if (root / ".mcp.json").exists():
        rep.problems.append("packs may not ship a custom .mcp.json server (could bypass PACE's temporal MCP wall)")
    if (root / "hooks").exists():
        rep.problems.append("packs may not ship a hooks/ directory (arbitrary command execution blocked by Skill Gate)")

    found = skills_of(root)
    if not found:
        rep.problems.append("no skills/<name>/SKILL.md")
    if sorted(man.get("skills", [])) != sorted(found):
        rep.problems.append(f"pace-pack.json skills {sorted(man.get('skills', []))} "
                            f"differ from the skill folders {sorted(found)}")
    clash = set(found) & set(skills_of(core))
    if clash:
        rep.problems.append(f"skill names already in the core: {sorted(clash)}")
    cases = eval_cases()
    for skill, f in found.items():
        meta, body = frontmatter(f.read_text(encoding="utf-8"))
        where = f"skills/{skill}"
        if meta.get("name") != skill:
            rep.problems.append(f"{where}: frontmatter name must be {skill!r}")
        d = meta.get("description", "")
        if not d:
            rep.problems.append(f"{where}: frontmatter description is required (it decides when the skill loads)")
        elif len(d) > MAX_DESCRIPTION:
            rep.problems.append(f"{where}: description longer than {MAX_DESCRIPTION} characters")
        if len(body.split()) < 40:
            rep.warnings.append(f"{where}: under 40 words; say what to check and which tools answer it")
        if "pace__" not in body and "pace." not in body and "simulate" not in body:
            rep.warnings.append(f"{where}: names no PACE tool; claims need a tool or a cited source")
    text = "\n".join(p.read_text(encoding="utf-8") for p in root.rglob("*.md"))
    for cid in leaked_cases(text, cases):
        rep.problems.append(f"names eval case {cid} (place and lap): skills must not carry eval cases")
    for s in grade_moves(text):
        rep.problems.append(f"tells the agent to move a grade (the simulator's grade is locked): {s!r}")

    ev = man.get("evals")
    if ev:
        f = root / ev
        if not f.exists():
            rep.problems.append(f"evals file {ev} not found")
        else:
            for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    c = json.loads(line)
                except json.JSONDecodeError:
                    rep.problems.append(f"{ev}:{i} is not JSON")
                    continue
                miss = EVAL_KEYS - set(c)
                if miss:
                    rep.problems.append(f"{ev}:{i} misses {sorted(miss)}")
    else:
        rep.warnings.append("no eval cases: the pack is scored on the core eval set only")
    return rep


def _sha(paths: list[Path], root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(str(p.relative_to(root)).replace("\\", "/").encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def _plugin_files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts]


def agent_version(packs: list[Path] | None = None, model: str | None = None,
                  checker_model: str | None = None) -> dict:
    """What shaped a card: prompt, core skills, packs, models and the simulator version."""
    from pace_f1.review.race import REVIEW_VERSION

    core = json.loads((CORE / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    v = {"review_version": REVIEW_VERSION,
         "master_prompt": _sha([MASTER_PROMPT], MASTER_PROMPT.parent),
         "core": {"name": core["name"], "version": core["version"], "sha": _sha(_plugin_files(CORE), CORE)},
         "packs": [], "model": model, "checker_model": checker_model}
    for p in packs or []:
        p = Path(p)
        man = json.loads((p / "pace-pack.json").read_text(encoding="utf-8"))
        v["packs"].append({"name": man["name"], "version": man["version"], "sha": _sha(_plugin_files(p), p)})
    v["id"] = hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()[:12]
    return v


SKILL_TEMPLATE = """---
name: {skill}
description: When to use this skill, in one or two sentences. The agent reads only this line to decide whether to open the skill, so name the situations (for example "a stop under a VSC at a track with a long pit lane").
---

# {title}

What a strategist checks in this situation, in plain steps. For each step, say
which PACE tool answers it (`pace.get_decision`, `pace.simulate`,
`pace.tyre_inventory`, `pace.circuit_card`, `pace.race_timeline`) or what a cited
source must show. Explain the simulator's locked grade; never move it. If the
know-how shows something the simulator cannot represent, say so in the card's
expert note.

## Limits

What this skill cannot tell, and when to send the case to an expert.
"""


def scaffold(root: Path, author: str, skill: str = "my-skill") -> Path:
    root = Path(root)
    name = root.name
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty")
    (root / ".claude-plugin").mkdir(parents=True)
    (root / "skills" / skill).mkdir(parents=True)
    (root / "evals").mkdir()
    desc = f"Skill pack {name} for the PACE-F1 strategy reviewer."
    (root / ".claude-plugin" / "plugin.json").write_text(json.dumps(
        {"name": name, "version": "0.1.0", "description": desc, "author": {"name": author}}, indent=2) + "\n",
        encoding="utf-8")
    (root / "pace-pack.json").write_text(json.dumps(
        {"schema": PACK_SCHEMA, "name": name, "version": "0.1.0", "author": author, "description": desc,
         "skills": [skill], "evals": "evals/cases.jsonl"}, indent=2) + "\n", encoding="utf-8")
    (root / "skills" / skill / "SKILL.md").write_text(
        SKILL_TEMPLATE.format(skill=skill, title=skill.replace("-", " ").capitalize()), encoding="utf-8")
    (root / "evals" / "cases.jsonl").write_text("", encoding="utf-8")
    return root


def _main() -> None:
    ap = argparse.ArgumentParser(prog="python -m pace_f1.agent.packs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("pack", nargs="+")
    n = sub.add_parser("new")
    n.add_argument("pack")
    n.add_argument("--author", required=True)
    n.add_argument("--skill", default="my-skill")
    w = sub.add_parser("version")
    w.add_argument("--pack", action="append", default=[])
    a = ap.parse_args()
    if a.cmd == "new":
        print(f"created {scaffold(Path(a.pack), a.author, a.skill)}; edit the skill, then validate it")
    elif a.cmd == "version":
        print(json.dumps(agent_version([Path(p) for p in a.pack]), indent=1))
    else:
        bad = False
        for p in a.pack:
            r = validate(p)
            print(f"{r.pack}: {'ok' if r.ok else 'BLOCKED'}")
            for x in r.problems:
                print(f"  problem: {x}")
            for x in r.warnings:
                print(f"  warning: {x}")
            bad |= not r.ok
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    _main()

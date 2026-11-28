# Adding your own skills: PACE-F1 skill packs

PACE-F1 reviews real in-race strategy calls. A race simulator sets each call's
grade from decision-time information only and locks it. A master agent then
explains the grade, and sends the case to an expert when the simulator may have
missed something. The agent's know-how lives in **skills**: short playbooks it
opens when a situation needs them, such as tyre offset, the safety car or the
undercut.

A **skill pack** is how a team, an engineer or an analyst adds their own know-how
without editing the core. The pack loads beside the core plugin, and the eval
harness measures whether it makes the reviews better before anyone relies on it.

## Quick start

```bash
# 1. create a pack from the template
python -m pace_f1.agent.packs new packs/my-team --author "My Team Strategy" --skill late-safety-car

# 2. write the skill: packs/my-team/skills/late-safety-car/SKILL.md

# 3. check the format and the rules
python -m pace_f1.agent.packs validate packs/my-team

# 4. compare the core agent with core + your pack on the same cases
python scripts/eval_pack.py --pack packs/my-team --limit 8     # a cheap first look
python scripts/eval_pack.py --pack packs/my-team               # the full gate

# 5. review one call with your pack loaded
python scripts/run_master.py --year 2024 --round 18 --driver LEC --lap 30 --pack packs/my-team
```

In Claude Code, load the core and your pack together:
`claude --plugin-dir plugin/pace-f1 --plugin-dir packs/my-team`.

`packs/pace-example-pack` is a complete example with one skill, "traffic after
the stop".

## What a pack contains

```
my-team/
  .claude-plugin/plugin.json    Claude Code plugin manifest
  pace-pack.json                {"schema": "pace_skill_pack/1", "name", "version",
                                 "author", "description", "skills": [...], "evals"}
  skills/<skill>/SKILL.md       one folder per skill
  evals/cases.jsonl             optional: calls your skills should handle well
```

Each `SKILL.md` starts with a header:

```markdown
---
name: late-safety-car
description: When to use the skill, in one or two sentences. The agent reads only this line to decide whether to open the skill.
---
```

The body says what a strategist checks, step by step, and which PACE tool answers
each step:

| Tool | Answers |
|---|---|
| `pace.get_decision` | state at the call: position, gaps, tyre, sets, stop cost, where a stop rejoins |
| `pace.simulate` | the options with expected points, the locked grade's evidence, the model's view, and `method` (what the simulator does and does not model) |
| `pace.tyre_inventory` | new sets left and where the count comes from |
| `pace.circuit_card` | passing model, safety-car and VSC rates, stop cost at the track |
| `pace.race_timeline` | running order, tyres and race-control messages up to the call |

## The rules

`validate` blocks a pack that breaks a rule the review depends on:

1. **The grade is locked.** The simulator grades every call before any research.
   A skill explains the grade and may send the case to an expert; it never tells
   the agent to raise, lower or override a grade.
2. **No eval cases in the skills.** A skill that names a case from the eval sets
   (track and lap) would be graded on its own answer key.
3. **No name clashes.** A pack and its skills cannot reuse the core's names.
4. **Decision-time facts only.** Tools come from the core, and every core tool
   refuses information from after the call. A pack that brings its own tool
   server gets a warning and needs a human review of its tools.

Warnings do not block a pack. For example, a skill that names no tool gets a
warning, because claims in a card need a tool result or a cited source.

## Eval cases

`evals/cases.jsonl` holds one call per line. Write your notes before you look at
the review of that call. The values below are illustrative:

```json
{"case_id": "sc-01", "year": 2024, "round": 12, "driver": "ABC", "lap": 50,
 "notes": "with 10 laps left a stop under the safety car gains more than ...",
 "author_verdict": "questionable", "author_call": "PIT_SOFT"}
```

`author_verdict` is `defensible`, `questionable` or `wrong`, and is optional. The
harness scores every card on the same measures as the core eval:

- the card keeps the locked grade;
- the checker approves the card;
- the agent writes an expert note when the expert found the call questionable;
- a judge on another model checks how many of the expert's reasons the card covers.

## The gate

`eval_pack.py` runs both agents on the same cases. It reuses outputs from the
same agent version, and writes
`artifacts/agents/eval/<year>/packs/<name>/compare.md`. A pack passes when, on the
cases both agents answered:

- every card keeps the locked grade;
- the checker approves no fewer cards than for the core, less one;
- mean coverage of the expert reasons drops by at most 0.05;
- no more cards contradict an expert reason;
- false-alarm expert notes rise by at most one.

## Versions and learning

Every card records its **agent version**: hashes of the master prompt, the core
skills and each pack, the model ids, and the simulator's `review_version`.
`python -m pace_f1.agent.packs version --pack packs/my-team` prints it. Two cards
with the same version id were made by the same agent.

The system improves through three loops. None of them trains model weights:

- **Knowledge.** New or better skills and packs, accepted through the gate.
- **Labels.** Expert answers and grade overrides grow the eval set. Both the
  simulator's grade and the expert's are kept. The grown set is the next gate.
- **Models.** The simulator is refitted each season from earlier seasons only.
  When expert feedback shows the simulator itself is wrong, the fix is a recorded
  decision (`docs/DECISIONS.md`), a new `review_version` and a rerun.

To move a pack into the core, open a pull request with the pack and its
`compare.md`.

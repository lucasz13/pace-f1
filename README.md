# PACE-F1

**An Open Harness for In-Race Formula 1 Strategy**

> *"Box, box." / "No, stay out, stay out…"*

PACE-F1 is an open-source, decision-time **in-race Formula 1 strategy review and live-advice harness** built around a hard architectural boundary: **a calibrated race simulator grades and advises every call using only what the pit wall knew at that lap; a team of language-model agents explains, researches, and escalates—and never decides or changes a grade.**

![PACE-F1 harness overview](assets/harness.png)

---

## Live Demo Highlights (2026 Season)

| Madrid 2026, Lap 14 — Instant Incident Call (Norris) | Austria 2026, Lap 12 — Over-Early Green Stop (Hamilton) |
|---|---|
| ![Madrid 2026 lap 14 call](assets/madrid_call.gif) | ![Austria 2026 lap 12 call](assets/austria_call.gif) |
| Stroll slows on track 42 s before VSC; PACE detects it in 1.5 s and calls **BOX** 5.8 s before Norris's last chance to pit. | PACE keeps Hamilton out from P2 (optimal stops L18 / L44, +6.2 pts across all 11 model versions) while reality boxes early on L12. |

---

## How It Works

1. **Decision-time Simulator (`src/pace_f1/sim/`, `src/pace_f1/review/`)**
   At every lap $k$ where a car could pit, PACE refits driver pace and monotone compound wear on laps $1\ldots k-1$ only (with hyperparameters from earlier seasons). It simulates the full field with common random numbers (CRN), per-circuit passing models (learned from 31,286 close-following pairs), per-circuit SC/VSC rates and remaining-duration distributions, rival undercut-cover behaviour, tyre inventory, and stint-length support limits.
2. **Error-Controlled Grading (`pace_f1.agent.verdict`)**
   Options are scored via **select-then-score** across a set of model versions (±25% wear, prior-season wear, 0.5×/2× passing, ±2 s stop cost, 3× rival cover, SC/VSC discount bounds). Betting **e-values** combined across the season with **e-BH** ($q=0.1$) control false discoveries under arbitrary dependence. Grades (`best`, `fine`, `alternative`, `mistake`, `blunder`, or `abstained`) are locked with SHA-256 fingerprints before any post-race research runs.
3. **Multi-Agent Explanation & Checker (`src/pace_f1/agent/`, `plugin/pace-f1/`)**
   A **master agent** (Claude Opus via headless Claude Code + race-pinned MCP tool server that refuses laps $\ge k$) writes a review card using 7 strategy playbooks ("skills") and 5 specialist helpers (rival scout, tyre scout, race researcher, hidden-information researcher, and an independent **checker** on a separate model that audits every claim against the same tool outputs, with one revision round). The agent's only way to disagree with the simulator is an **expert note** that escalates the case to a human.
4. **Gated Skill Packs (`packs/`, `docs/SKILL_PACKS.md`)**
   Teams or analysts extend the agent with domain playbooks in Claude Code's plugin format without editing the core. Every pack must pass a static rules validator (no grade overrides, no leaked eval cases, no name clashes) and a paired evaluation gate against the core agent.
5. **Live Advice & Decision Explorer (`review/window.py`, `review/live.py`, `site/`)**
   Run lap-by-lap without hindsight or the team's future plan, the same simulator ranks the next pit window in ~9 s/green lap (42 s under a flag) on a laptop CPU with **no API cost**, accepts team-only inputs (`configs/team_info.yaml`), and generates traceable code-backed briefs. The static web explorer (`site/index.html`) displays every graded race with zero setup.

---

## Key Results (2024 Dev & 2025 Frozen Test)

- **Grading without crying wolf (E1):** Across **6,533 decision points** (3,183 in 2024; 3,350 in 2025), PACE flags **0** mistakes in 2024 and **2** in 2025 (both McLaren cars under the Qatar 2025 safety car) with **0/24 false alarms** on expert-defensible calls. An outcome-based review flags **~32.5%** of all calls, including **8/24** defensible calls (McNemar $p = 0.008$).
- **Independent checker keeps cards factual (E2):** Unsupported claims drop from **1.2 → 0.2 per card** on 2024 development calls (10/12 clean cards; **0.8/card** on held-out 2025 calls). An LLM grading without the simulator agrees with the simulator on only **46%** of calls, produces **5.0** unsupported claims/card, and recalls the real race outcome on **61%**.
- **Skill-pack evaluation gate (E4):** On the 12 dev calls, `packs/pace-example-pack` was **blocked by the gate** (checker approvals dropped 11/12 → 8/12; reason coverage 0.73 → 0.68).
- **Live advice vs. F1 StratLab & real teams (E5):** On 15 race–car cases from 2025 (901 advised laps, 64 scored free calls, simulator-scored):

| Caller | Points lost / call | 95% CI | Best option | Misses > 1 pt | Time / lap | API cost |
|---|---:|---|---:|---:|---|---|
| **PACE review** | **0.07** | 0.02–0.15 | 89% | 1 | 100–120 s | None |
| **PACE live** | **0.18** | 0.10–0.28 | 67% | 3 | 9 s (42 s flag) | None |
| F1 StratLab (LLM) | 0.30 | 0.16–0.47 | 62% | 8 | 11.9 s | ~$0.50 / race |
| Real team | 0.35 | 0.19–0.53 | 64% | 8 | — | — |
| F1 StratLab (no LLM) | 0.44 | 0.25–0.66 | 56% | 9 | 0.3 s | None |

![E5 live advice comparison](assets/compare.png)

---

## Quick Start

### 1. Try the Interactive Demo & Decision Explorer (No Install / No API Key)
- **Interactive Pit-Wall Demo (*Box or Stay Out?*):** Open [`site/demo/index.html`](site/demo/index.html) directly in your browser (works offline over `file://`) to play the 10-second pit-call challenge, test the live MCP temporal wall (`403 REFUSED` for laps $\ge k$), inspect real independent-checker catches, and run the skill-pack validator.
- **Decision Explorer (6,533 graded calls):** Open [`site/index.html`](site/index.html) (or run `python -m http.server -d site 8000`) to inspect every graded 2024 and 2025 race, evidence breakdown, and review card.

### 2. Install the Python Package
Requires Python 3.11 or 3.12 (`uv` recommended):

```bash
uv sync --extra bayes-cpu --extra agent --extra dev
# Or with pip:
pip install -e ".[bayes-cpu,agent,dev]"
```

### 3. Verify Locked Verdicts Offline (No API Key)
```bash
python -m pace_f1.agent.verdict --year 2024 --verify
python -m pace_f1.agent.verdict --year 2025 --verify
```

### 4. Rebuild Local Timing Data (Optional — Required to Re-Run Simulations)
Raw Formula 1 timing feeds are **not** redistributed. Rebuild them locally from FastF1 / OpenF1:

```bash
pace-f1 data download --config configs/data/default.yaml --resume
pace-f1 data normalize
pace-f1 data clean
pace-f1 data validate
```

### 5. Run the Multi-Agent Reviewer (Requires Anthropic API Key)
Copy `.env.example` to `.env` and set your own `ANTHROPIC_API_KEY`:

```bash
cp .env.example .env
# Edit .env and add ANTHROPIC_API_KEY=sk-ant-...
```

Then run a single review or load the Claude Code plugin directly:

```bash
# Review one call with the master + helpers + independent checker
python scripts/run_master.py --year 2024 --round 18 --driver LEC --lap 30

# Or launch Claude Code interactively with the core plugin (+ optional skill pack)
claude --plugin-dir plugin/pace-f1 --plugin-dir packs/pace-example-pack
```

### 6. Build & Gate Your Own Skill Pack
See [`docs/SKILL_PACKS.md`](docs/SKILL_PACKS.md) for the full guide:

```bash
python -m pace_f1.agent.packs new packs/my-team --author "My Team" --skill late-safety-car
python -m pace_f1.agent.packs validate packs/my-team
python scripts/eval_pack.py --pack packs/my-team --limit 8
```

### 7. Run Tests
```bash
# Pure offline tests (no local FastF1/OpenF1 data rebuild required)
pytest -q tests/agents tests/unit \
  --ignore=tests/unit/test_ambiguity.py \
  --ignore=tests/unit/test_gym_env.py \
  --ignore=tests/unit/test_random_vsc.py \
  --ignore=tests/unit/test_sim_calibration.py \
  --ignore=tests/unit/test_wrappers.py
```
*(The full suite—including `tests/review`, `tests/data_contracts`, and `tests/simulator_parity` on real races—passes once local silver tables and pace models are rebuilt.)*

---

## Repository Structure

```text
pace-f1-release/
├── src/pace_f1/              # Simulator, review engine, live planner, MCP server, verdict lock, skill-pack validator
├── plugin/pace-f1/           # Claude Code plugin manifest, MCP config, and 7 core strategy skills
├── packs/pace-example-pack/  # Example skill pack (pit-exit traffic)
├── scripts/                  # Data rebuild, season review, live/instant replay, benchmarks (E1–E5), explorer builder
├── configs/                  # Team-only info channel, regulatory stint caps, data configs
├── artifacts/
│   ├── review/2024|2025/     # Locked SHA-256 verdicts (verdicts.jsonl), summaries, and review cards
│   ├── agents/               # Released master review cards, E2 summaries, and E4 skill-pack gate output
│   ├── bench/                # E1 grader comparison & known-case summaries
│   └── simulator/            # Held-out simulator calibration & per-circuit passing models
├── data/                     # Expert eval sets (data/eval/), tyre inventories, stint support, manifests
├── site/                     # Static Decision Explorer (index.html + data/), Pit Wall page, 2026 top-10 page
├── docs/                     # Skill pack guide, decision log (DECISIONS.md), frozen known cases, results
├── assets/                   # Figures & 2026 demo GIFs
└── tests/                    # Unit, parity, agent, review, and data-contract test suites
```

---

## Licences & Disclaimer

- **Code:** MIT Licence ([`LICENSE`](LICENSE)).
- **Published Data** (locked verdicts, eval sets, expert labels & notes, review cards, explorer data): **CC BY-NC-SA 4.0** ([`LICENSE-DATA.md`](LICENSE-DATA.md)), following OpenF1's terms. Raw timing and telemetry are not redistributed.
- **Citation:** See [`CITATION.cff`](CITATION.cff).
- **Disclaimer:** This project is unofficial and is not associated in any way with the Formula 1 companies. F1, FORMULA ONE, FORMULA 1, FIA FORMULA ONE WORLD CHAMPIONSHIP, GRAND PRIX and related marks are trade marks of Formula One Licensing B.V.

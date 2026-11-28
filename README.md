# PACE-F1

**An Open Multi-Agent Harness for In-Race Formula 1 Strategy**

> *"Box, box." / "No, stay out, stay out…"*

PACE-F1 is an open-source, decision-time **Formula 1 race strategy harness and research testbed** built on a strict separation of authority: **verified quantitative tools decide, while bounded language-model agents explain, verify, and escalate—never making or altering a call.**

![PACE-F1 three-stage multi-agent workflow](assets/harness.png)

---

## Live Demo Highlights (2026 Season)

Try the full offline interactive booth demo directly in your browser ([`site/demo/index.html`](site/demo/index.html)) or inspect all 6,533 graded 2024–2025 calls in the static Decision Explorer ([`site/index.html`](site/index.html)).

| Madrid 2026, Lap 14 — Instant Incident Call (Norris) | Austria 2026, Lap 12 — Over-Early Green Stop (Hamilton) |
|---|---|
| ![Madrid 2026 lap 14 call](assets/madrid_call.gif) | ![Austria 2026 lap 12 call](assets/austria_call.gif) |
| Stroll slows on track 42 s before VSC; PACE detects it in 1.5 s and calls **BOX** 5.8 s before Norris's last chance to pit (updates in <30 ms, 0 LLM calls). | PACE keeps Hamilton out from P2 (optimal stops L18 / L44, +6.2 pts across all 11 model versions) while reality boxes early on L12. |

---

## Requirements & Installation

- **Python:** 3.11 or 3.12 (`uv` recommended, or `pip`).
- **No API key required** to browse the interactive demo (`site/demo/index.html`), explore all 6,533 graded calls (`site/index.html`), verify locked SHA-256 verdicts, or run the simulator and live pit-window advisor on a laptop CPU.
- **Anthropic API key + [Claude Code](https://docs.anthropic.com/en/docs/claude-code) CLI** required *only* if you want to run the 6-agent card generator (`scripts/run_master.py`) or evaluate custom skill packs (`scripts/eval_pack.py`). Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`.
- **Optional local data rebuild:** Raw Formula 1 timing feeds are not redistributed; to re-run simulations locally, `pace-f1 data download` fetches public sessions via [FastF1](https://github.com/theOehrly/Fast-F1) and [OpenF1](https://openf1.org).

```bash
# Recommended (uv)
uv sync --extra bayes-cpu --extra agent --extra dev

# Or with pip
pip install -e ".[bayes-cpu,agent,dev]"
```

*(On Linux with CUDA, replace `bayes-cpu` with `bayes` for GPU-accelerated JAX/NumPyro pace fits.)*

---

## How It Works

### What You Can Use PACE-F1 For (Utilization Scenarios)

1. **Ex-Ante Strategy Grading (Post-Race Audit):** Evaluate any real in-race pit call using *only* what the pit wall knew at lap $k$, separating decision quality from safety-car luck and assigning calibrated grades (`best`, `fine`, `alternative`, `mistake`, `blunder`, or `abstained`).
2. **Live Pit-Window Advice:** Run lap-by-lap with no hindsight and no knowledge of the team's future plan to rank the next stop lap and tyre compound in ~9 s per green lap (42 s under a flag) on a laptop CPU with zero LLM cost—with an input channel (`configs/team_info.yaml`) for team-only knowledge such as punctures or practice tyre-life estimates.
3. **Instant Incident Calls & Hindsight Decision Maps:** React to a car slowing on track before Race Control declares a safety car or virtual safety car (sub-30 ms telemetry hazard updates, as in Madrid 2026 Lap 14), or scan an entire race in hindsight to locate which stop lap truly paid best.
4. **Audited Multi-Agent Explanations & Extensible Team Playbooks:** Generate human-checkable review cards that explain *why* a grade holds, automatically escalate doubtful calls to human strategists, and let teams plug in custom domain playbooks (`SKILL.md`) gated by automated reliability checks.

### Framework Components Powering These Scenarios

- **20-Car Decision-Time Simulator & Statistical Grading Engine (`src/pace_f1/sim/`, `src/pace_f1/review/`):** At each candidate pit lap $k$, refits driver pace and monotone compound wear on laps $<k$ only (with prior-season hyperparameters), models stochastic rival undercut-cover and safety-car pit behaviour, per-circuit passing odds (learned from 31,286 close-following pairs), tyre allocations, and stint limits. Grades use common random numbers (CRN), select-then-score estimation across a model-version ambiguity set, betting e-values, and season-wide e-value Benjamini–Hochberg (e-BH) false discovery rate control ($q=0.1$), locked with SHA-256 fingerprints before any agent runs.
- **Model Context Protocol (MCP) Temporal Wall & Six-Agent Team (`src/pace_f1/agent/`, `plugin/pace-f1/`):** Agents access race state exclusively through five race-pinned MCP tools (`get_decision`, `simulate`, `tyre_inventory`, `circuit_card`, `race_timeline`) that programmatically refuse queries for laps $\ge k$. Two parallel pre-lock scouts (Rival & Tyre Scouts, Claude Sonnet) summarize decision-time state; the Master agent (Claude Opus) reads primary simulator outputs directly and drafts the card using seven core playbooks; two post-lock researchers (Race & Hidden-Information, Claude Sonnet) add quarantined hindsight context on contested calls; and an **Independent Checker** (separate model, Claude Sonnet) verifies every claim against the same MCP tool results with one revision round. Agents can never change a locked grade—their only disagreement channel is a structured `expert_note` escalating the case to a human.
- **Two-Stage Skill-Pack Gate (`pace_f1.agent.packs`, `packs/`):** External playbooks in Claude Code's plugin format must pass a static rule validator (blocking grade overrides, evaluation-case leakage, and core name clashes) and a paired empirical regression gate against the core agent before shipping.
- **Decision Explorer & Interactive Booth UI (`site/`):** Zero-setup static web interfaces for inspecting every graded race (`site/index.html`) and playing the live *Box or Stay Out?* pit-wall challenge (`site/demo/index.html`).

---

## Quick Start

### 1. Try the Interactive Demo & Decision Explorer (No Install / No API Key)
- **Interactive Pit-Wall Demo (*Box or Stay Out?*):** Open [`site/demo/index.html`](site/demo/index.html) directly in your browser (works offline over `file://`) to play the 10-second challenge, probe the MCP wall (`403 REFUSED` for laps $\ge k$), inspect real checker catches, and test the skill-pack validator.
- **Decision Explorer (6,533 graded calls):** Open [`site/index.html`](site/index.html) (or serve locally with `python -m http.server -d site 8000`).

### 2. Verify Locked Verdicts Offline (No API Key)
```bash
python -m pace_f1.agent.verdict --year 2024 --verify
python -m pace_f1.agent.verdict --year 2025 --verify
```

### 3. Rebuild Local Timing Data (Optional — Required to Re-Run Simulations)
```bash
pace-f1 data download --config configs/data/default.yaml --resume
pace-f1 data normalize
pace-f1 data clean
pace-f1 data validate
```

### 4. Run the Multi-Agent Reviewer (Requires Anthropic API Key)
```bash
cp .env.example .env
# Add ANTHROPIC_API_KEY=sk-ant-... to .env (never commit .env)

# Review one call with Master + Scouts/Researchers + Independent Checker
python scripts/run_master.py --year 2024 --round 18 --driver LEC --lap 30

# Or launch Claude Code interactively with the core plugin (+ optional skill pack)
claude --plugin-dir plugin/pace-f1 --plugin-dir packs/pace-example-pack
```

### 5. Build & Gate Your Own Skill Pack
See [`docs/SKILL_PACKS.md`](docs/SKILL_PACKS.md) for the full guide:
```bash
python -m pace_f1.agent.packs new packs/my-team --author "My Team" --skill late-safety-car
python -m pace_f1.agent.packs validate packs/my-team
python scripts/eval_pack.py --pack packs/my-team --limit 8
```

### 6. Run Offline Tests
```bash
pytest -q tests/agents tests/unit \
  --ignore=tests/unit/test_ambiguity.py \
  --ignore=tests/unit/test_gym_env.py \
  --ignore=tests/unit/test_random_vsc.py \
  --ignore=tests/unit/test_sim_calibration.py \
  --ignore=tests/unit/test_wrappers.py
```
*(The full suite—including `tests/review`, `tests/data_contracts`, and `tests/simulator_parity` on real races—passes once local silver tables and pace models are rebuilt.)*

---

## Key Results

### Data Split Protocol (Strictly Leak-Free)
- **Model Training & Priors (2018–2023):** Hierarchical pace/wear priors, per-circuit passing model (31,286 close-following pairs), rival undercut/flag behaviour, and SC/VSC rates and durations.
- **Development Season (2024):** Grading thresholds, simulator realism checks, core playbooks, and 32 blind expert-labelled calls (half-distance replay calibration: Spearman **0.91**, MAE **1.32** places).
- **Frozen Test Season (2025):** Evaluated once with everything frozen, including 11 held-out blind expert calls and 15 live-advice race–car cases (calibration: Spearman **0.81–0.82**, MAE **1.92** places).
- **Out-of-Scope Exploratory Cases (2026):** New technical regulations; used outside the formal benchmark for the Madrid L14 / Austria L12 live and instant demonstrations (calibration on R1–17: Spearman **0.86**, MAE **1.70** places).

> [!IMPORTANT]
> **Main Conclusion:** Separating decision authority (calibrated ex-ante simulator) from explanation (bounded multi-agent team + independent cross-model checker) eliminates outcome-bias false alarms (**0/24** vs. **8/24** for outcome review, $p=0.008$), cuts unsupported LLM claims **6×** (**1.2 → 0.2/card**), catches skill-pack regressions before deployment (**11/12 → 8/12** blocked), and roughly halves points lost per call in live replay (**0.18** vs. **0.30** for F1 StratLab and **0.35** for real teams, simulator-scored).

### Summary Across Experiments (E1–E5)

- **E1 — Judging Decisions vs. Outcomes (6,533 calls across 2024–2025):** PACE flags **0** mistakes in 2024 and **2** in 2025 (both McLaren cars at the Qatar 2025 safety car) with **0/24 false alarms** on expert-defensible calls. Outcome-based review flags **32.5%** of all calls, including **8/24** defensible calls (exact McNemar $p=0.008$).
- **E2 — Independent Checker & Hindsight Leakage:** Without the simulator, an LLM judge recalls real race outcomes on **61%** of 28 labelled 2024 calls, agrees with simulator grades on only **46%**, and makes **5.0** unsupported claims/card. Adding the Independent Checker + 1 revision round cuts unsupported claims from **1.2 → 0.2/card** on 2024 development calls (10/12 clean), rising to **0.8/card** on frozen 2025 held-out calls (coverage 0.73 → 0.56).
- **E4 — Regression-Gated Skill Packs:** Adding a sensible, rule-compliant **pit-exit traffic** playbook (`packs/pace-example-pack`) forced extra multi-car factual synthesis and introduced subtle comparison slips—dropping checker approval from **11/12 → 8/12** and coverage from **0.73 → 0.68**. The empirical gate automatically **blocked** it.
- **E5 — Live Advice vs. F1 StratLab & Real Teams (15 race–car cases of 2025, 901 laps, 64 scored free calls, simulator-scored):**

| Caller | Points lost / call | 95% CI | Best option | Misses > 1 pt | Time / lap | API cost |
|---|---:|---|---:|---:|---|---|
| **PACE review** | **0.07** | 0.02–0.15 | 89% | 1 | 100–120 s | None |
| **PACE live** | **0.18** | 0.10–0.28 | 67% | 3 | 9 s (42 s flag) | None |
| F1 StratLab (LLM) | 0.30 | 0.16–0.47 | 62% | 8 | 11.9 s | ~$0.50 / race |
| Real team | 0.35 | 0.19–0.53 | 64% | 8 | — | — |
| F1 StratLab (no LLM) | 0.44 | 0.25–0.66 | 56% | 9 | 0.3 s | None |

![E5 live advice comparison](assets/compare.png)

### Worked Example: Qatar 2025, Lap 7 (Norris — Safety Car)

When the safety car came out on Lap 7 of the 2025 Qatar Grand Prix (frozen test season), 16 of 19 cars pitted immediately for a ~16 s cheap stop instead of a 27 s green stop. McLaren kept both Norris and Piastri out, stopping on Laps 25 and 44.
- **In E1 (Grading):** PACE graded both McLaren calls as **mistakes** (~6.6 expected championship points lost for Norris)—the *only* two season-wide flags across 3,350 2025 decision points—while maintaining **0/8** false alarms on held-out defensible calls.
- **In E5 (Live Advice):** Without hindsight or McLaren's future plan, **PACE live called BOX on Lap 7** (the exact lap the flag came out) and kept calling box throughout the safety car (Laps 7–10), whereas F1 StratLab (LLM) waited until Lap 9.

![Qatar 2025 lap-by-lap live advice comparison](assets/live_qatar.png)

---

## Citation

If you use PACE-F1, its locked 2024–2025 verdicts, or the interactive benchmark in your research, please cite our preprint (and see [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{liu2026pacef1,
  author       = {Liu, Zelong},
  title        = {{PACE-F1}: An Open Harness for In-Race {Formula 1} Strategy},
  year         = {2026},
  eprint       = {2611.XXXXX},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  note         = {Preprint; code and data at https://github.com/lucasz13/pace-f1}
}
```
*(Update `2611.XXXXX` once the arXiv identifier is assigned.)*

---

## Licences & Disclaimer

- **Code:** MIT Licence ([`LICENSE`](LICENSE)).
- **Published Data** (locked verdicts, eval sets, expert labels & notes, review cards, explorer data): **CC BY-NC-SA 4.0** ([`LICENSE-DATA.md`](LICENSE-DATA.md)), following OpenF1's terms. Raw timing and telemetry are not redistributed.
- **Disclaimer:** This project is unofficial and is not associated in any way with the Formula 1 companies. F1, FORMULA ONE, FORMULA 1, FIA FORMULA ONE WORLD CHAMPIONSHIP, GRAND PRIX and related marks are trade marks of Formula One Licensing B.V.

# PACE-F1

**An Open Multi-Agent Harness for In-Race Formula 1 Strategy**

> *"Box, box." / "No, stay out, stay out…"*

PACE-F1 is an open-source, decision-time **Formula 1 race strategy harness and research testbed** built on a strict separation of authority: **verified quantitative tools decide, while bounded language-model agents explain and audit—never making or altering a call.**

![PACE-F1 three-stage multi-agent workflow](assets/harness.png)

---

## Live Demo Highlights (2025–2026 Seasons)

Try the full offline interactive demos directly in your browser—no install or API key required:
- **Interactive 22-Car Pit-Wall Strategy Copilot:** [`site/pitwall_demo/index.html`](site/pitwall_demo/index.html) ([live GitHub Pages](https://lucasz13.github.io/pace-f1/pitwall_demo/))
- **Interactive *Box or Stay Out?* Booth Challenge:** [`site/demo/index.html`](site/demo/index.html) ([live GitHub Pages](https://lucasz13.github.io/pace-f1/demo/))
- **6,533-Call Decision Explorer (2024–2025):** [`site/index.html`](site/index.html) ([live GitHub Pages](https://lucasz13.github.io/pace-f1/))
- **AAMAS 2027 Interactive Video Slideshow & Visual Walkthrough:** [`site/video_deck/index.html`](site/video_deck/index.html) ([live GitHub Pages](https://lucasz13.github.io/pace-f1/video_deck/))

### 1. Interactive 22-Car F1 Pit-Wall Copilot (Austria 2026, Antonelli L43–L45)

![PACE-F1 Interactive 22-Car Pit-Wall Copilot Demo](assets/pitwall_demo.gif)

End-to-end replay on real 2026 Austrian Grand Prix 22-car telemetry covering all four framework tasks: **(1) Live Pit Advice** (full-grid CPU simulator advises staying out on Lap 43 and targeting Lap 45 Hards), **(2) Evaluate Team Call** (locked pre-call audit grades Lap 44 Stay Out as a valid `ALTERNATIVE` with zero false alarms), **(3) MCP Wall Protection** (blocks recorded post-call results with `403 REFUSED` so agents read only Lap ≤ 44 data), and **(4) Governance & Skill Gate** (logs a human-review annotation while the two-stage Skill Gate validates a new `per-race-tyre-deg` pack).

### 2. Side-by-Side Race Call Replays (PACE vs. Reality)

| Norris — Madrid 2026, Lap 14 (Instant VSC Call) | Piastri — Qatar 2025, Lap 7 (Exact SC Lap) | Hamilton — Austria 2026, Lap 12 (Green-Flag Stay Out) |
|---|---|---|
| ![Madrid 2026 lap 14 Norris call](assets/madrid_call.gif) | ![Qatar 2025 lap 7 Piastri call](assets/qatar_piastri_call.gif) | ![Austria 2026 lap 12 Hamilton call](assets/austria_call.gif) |
| Stroll slows on track 42 s before VSC; PACE detects it in 1.5 s and calls **BOX** 5.8 s before Norris's pit commit (<30 ms online lookup, ~15 s VSC gain, 0 LLM calls). | PACE calls **BOX** on the exact Safety Car lap (+3.1 pts, free stop ahead of VER) while McLaren stays out and loses the win (P1 → P2). | PACE keeps Hamilton out in P2 (+5.88 pts across all 11 model variants) while Ferrari boxes early on L12 into P11 traffic. |

---

## Requirements & Installation

- **Python:** 3.11 or 3.12 (`uv` recommended, or `pip`).
- **No API key required** to browse the interactive demo (`site/demo/index.html`), explore all 6,533 graded calls (`site/index.html`), verify locked SHA-256 verdicts, or run the simulator and live pit-window advisor on a laptop CPU.
- **Anthropic API key + [Claude Code](https://docs.anthropic.com/en/docs/claude-code) CLI** required *only* if you want to run the 6-agent card generator (`scripts/run_master.py`) or evaluate custom skill packs (`scripts/eval_pack.py`). Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`.
- **Optional local data rebuild:** Raw Formula 1 timing feeds are not redistributed; to re-run simulations locally, `pace-f1 data download` fetches public sessions via [FastF1](https://github.com/theOehrly/Fast-F1) and [OpenF1](https://openf1.org).

```bash
# Recommended (uv)
uv sync --extra bayes-cpu --extra agent --extra rl --extra dev

# Or with pip
pip install -e ".[bayes-cpu,agent,rl,dev]"
```

*(On Linux with CUDA, replace `bayes-cpu` with `bayes` for GPU-accelerated JAX/NumPyro pace fits.)*

---

## PACE-F1 Framework

### Use Scenarios

1. **Ex-Ante Strategy Grading (Post-Race Audit):** Evaluate any real in-race pit call using *only* what the pit wall knew at lap $k$, separating decision quality from safety-car luck and assigning calibrated grades (`best`, `fine`, `alternative`, `mistake`, `blunder`, or `abstained`).
2. **Live Pit-Window Advice:** Run lap-by-lap with no hindsight and no knowledge of the team's future plan to rank the next stop lap and tyre compound in ~9 s per green lap (42 s under a flag) on a laptop CPU with zero LLM cost—with an input channel (`configs/team_info.yaml`) for team-only knowledge such as punctures or practice tyre-life estimates.
3. **Instant Incident Calls & Hindsight Decision Maps:** React to a car slowing on track before Race Control declares a safety car or virtual safety car (sub-30 ms telemetry hazard updates, as in Madrid 2026 Lap 14), or scan an entire race in hindsight to locate which stop lap truly paid best.
4. **Audited Multi-Agent Explanations & Extensible Team Playbooks:** Generate human-checkable review cards that explain *why* a grade holds, automatically escalate doubtful calls to human strategists, and let teams plug in custom domain playbooks (`SKILL.md`) gated by automated reliability checks.

### Framework Components Powering These Scenarios

- **Full-Grid Decision-Time Simulator & Statistical Grading Engine (`src/pace_f1/sim/`, `src/pace_f1/review/`):** At each candidate pit lap $k$, refits driver pace and monotone compound wear on laps $<k$ only (with prior-season hyperparameters), models stochastic rival undercut-cover and safety-car pit behaviour, per-circuit passing odds (learned from 31,286 close-following pairs), tyre allocations, and stint limits across the full grid (20 cars in 2024–2025; 22 cars from 2026). Grades use common random numbers (CRN), select-then-score estimation across a model-version ambiguity set, betting e-values, and season-wide e-value Benjamini–Hochberg (e-BH) false discovery rate control ($q=0.1$), fixed with SHA-256 fingerprints before any agent runs.
- **Model Context Protocol (MCP) Wall & Multi-Agent Analysis (`src/pace_f1/agent/`, `plugin/pace-f1/`):** Agents access race state exclusively through five race-pinned MCP tools (`get_decision`, `simulate`, `tyre_inventory`, `circuit_card`, `race_timeline`) scoped to the current lap (`--max-lap <k>`), programmatically refusing queries for future laps (`> k`). Two parallel pre-lock agents (Rival Gaps & Tyre State, Claude Sonnet) summarize current-lap state; the Master Agent (Claude Opus) reads primary simulator outputs directly and drafts the report using seven core skills (four workflow skills + three domain-defined F1 skills); two post-lock agents (Race Result & Hidden Info, Claude Sonnet) add quarantined hindsight context on contested calls; and a **Checker** (separate model tier, Claude Sonnet) audits every claim against the same MCP tool results with one revision round. Agents can never alter a fixed grade—their only escalation channel is a structured annotation (`expert_note`) sent to a human reviewer.
- **Human-in-the-Loop Governance & Skill Gate (`pace_f1.agent.packs`, `packs/`):** External skill packs in Claude Code's plugin format must pass a static validator (blocking grade overrides, eval-case leakage, core name clashes, and external `.mcp.json` servers) and a paired empirical regression test before shipping.
- **Decision Explorer & Interactive Booth UI (`site/`):** Zero-setup static web interfaces for inspecting every graded race (`site/index.html`) and playing the live *Box or Stay Out?* pit-wall challenge (`site/demo/index.html`).

---

## Quick Start

### 1. Try the Interactive Demos & Decision Explorer (No Install / No API Key)
- **Interactive 22-Car Pit-Wall Strategy Copilot:** Open [`site/pitwall_demo/index.html`](site/pitwall_demo/index.html) directly in your browser to watch and query the live 22-car Austria 2026 pit-wall console across all three stages.
- **Interactive Booth Demo (*Box or Stay Out?*):** Open [`site/demo/index.html`](site/demo/index.html) directly in your browser (works offline over `file://`) to play the 10-second challenge, probe the MCP Wall (`403 REFUSED` for post-call laps $> k$), inspect real Checker catches, and test the Skill Gate validator.
- **Decision Explorer (6,533 graded calls):** Open [`site/index.html`](site/index.html) (or serve locally with `python -m http.server -d site 8000`).
- **AAMAS 2027 Video Slideshow & Visual Module Walkthrough:** Open [`site/video_deck/index.html`](site/video_deck/index.html) to preview the timed 15-slide presentation and 4 pure-visual module animations.

### 2. Verify Locked Verdicts Offline (No API Key)
```bash
python -m pace_f1.agent.verdict --year 2024 --verify
python -m pace_f1.agent.verdict --year 2025 --verify
```

### 3. Rebuild Local Timing Data (Optional — Required to Re-Run Simulations or MCP Server)
Because raw Formula 1 timing feeds are not redistributed, running the live simulator or `pace_f1.agent.mcp_server` locally requires first downloading public timing data and building local silver tables and pace models:
```bash
pace-f1 data download --config configs/data/default.yaml --resume
pace-f1 data normalize
pace-f1 data clean
pace-f1 data validate
```

### 4. Run the Multi-Agent Reviewer (Requires Local Silver Data + Anthropic API Key)
```bash
cp .env.example .env
# Add ANTHROPIC_API_KEY=<your-anthropic-api-key> to .env (never commit .env)

# Review one call with Master + Specialists + Checker (enforces --max-lap automatically)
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
*(108 offline tests pass out of the box. The full suite—including `tests/review`, `tests/data_contracts`, and `tests/simulator_parity` on real races—passes once local silver tables and pace models are rebuilt.)*

---

## Key Results

### Evaluation Protocol & Transparency Notes
- **Model Priors (2018–2023):** Hierarchical pace/wear priors, per-circuit passing model (31,286 close-following pairs), rival undercut/flag behaviour, and SC/VSC durations.
- **2024–2025 Benchmark (6,533 candidate points):** Evaluated across 2024 (3,183 points, half-distance calibration Spearman **0.91**, MAE **1.32** places) and 2025 (3,350 points, calibration Spearman **0.81–0.82**, MAE **1.92** places), plus 43 **author-annotated** blind human-reviewer labels (`data/eval/`). All iterative rule refinements—including 2025 inventory/e-BH confirmation settings (`D-108`, `D-109`) and live-mode updates (`D-114`, `D-115`)—are documented transparently in [`docs/DECISIONS.md`](docs/DECISIONS.md).
- **2026 Reconstructed Case Studies:** New technical regulations (22-car grid); used outside the formal benchmark for the Madrid L14 (`D-119`, `D-120`) and Austria L12 / L44 interactive demonstrations (calibration on R1–17: Spearman **0.86**, MAE **1.70** places).
- **Selective Grading (53.6% Abstention on Public Feeds):** PACE deliberately abstains on **3,504 / 6,533 (53.6%)** candidate points rather than extrapolating unsupported counterfactuals—primarily early-race laps where no alternative satisfies conservative public-data stint caps (`36.5%`), unknown pre-race used-tyre wear (`10.3%`), the unmodelled 2025 Monaco two-stop rule (`2.9%`), and missing/conflicting public feeds (`4.0%`). Over **92%** of these abstentions stem from observability limits that real F1 pit walls already possess (Friday long-run stint limits, exact used-set mileage, race-specific rules) and can supply via `configs/team_info.yaml`.

> [!IMPORTANT]
> **Main Conclusion:** Separating decision authority (calibrated ex-ante simulator) from explanation (bounded multi-agent analysis + Checker audit) eliminates outcome-bias false alarms on valid calls (**0/24** vs. **8/24** for outcome review, $p=0.008$), cuts factual errors **6×** (**1.2 → 0.2/report** on 2024 dev calls), catches skill-pack regressions before deployment (**11/12 → 8/12** blocked), and achieves lower point-estimate loss in live replay (**0.18** vs. **0.30** for F1 StratLab and **0.35** for real teams, simulator-scored).

### Summary Across Experiments (E1–E5)

- **E1 — Judging Decisions vs. Outcomes (6,533 candidate points, 3,029 judged across 2024–2025):** PACE flags **0** mistakes in 2024 and **2** in 2025 (both McLaren cars at the Qatar 2025 safety car) with **0/24 false alarms** on author-annotated valid calls. Outcome-based review flags **32.5%** of calls, including **8/24** valid calls (exact McNemar $p=0.008$).
- **E2 — Checker Audit & Hindsight Leakage:** Without the simulator, an LLM judge recalls real race outcomes on **61%** of 28 labelled 2024 calls, agrees with simulator grades on only **46%**, and averages **5.0** factual errors/review. Adding a separate-tier Checker (`Claude Sonnet` auditing `Claude Opus`) + 1 revision round cuts factual errors from **1.2 → 0.2/report** on 2024 dev calls (10/12 clean), rising to **0.8/report** on 2025 held-out calls (coverage 0.73 → 0.56).
- **E4 — Regression-Gated Skill Packs:** Adding a sensible, rule-compliant **pit-exit traffic** skill pack (`packs/pace-example-pack`) forced extra multi-car comparisons and caused subtle factual slips—dropping Checker approval from **11/12 → 8/12** and coverage from **0.73 → 0.68** ($n=12$). The Skill Gate automatically **blocked** it.
- **E5 — Live Advice vs. F1 StratLab & Real Teams (15 race–car cases of 2025, 901 laps, 64 scored free calls, scored by PACE's snapshot simulator):** PACE live achieves the lowest point-estimate loss (**0.18** vs. **0.30** / **0.35** pts/call) and calls SC stops on the exact flag lap; given the small 15-case sample, paired 95% CIs vs. StratLab (LLM) (`[-0.03, +0.30]`) and real teams (`[-0.003, +0.37]`) cross zero, making E5 a directional demonstration.
- **Instant Telemetry Flag Alert (Madrid 2026 L14):** Pre-computes a per-lap continuation table offline (~171 s/car/lap) so online telemetry-hazard updates run in **<30 ms per tick** (0 LLM calls).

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
  author       = {Liu, Zelong and Zhang, Peng and Lin, Ruofan and Liu, Chao},
  title        = {{PACE-F1}: Simulator-Grounded Multi-Agent Framework for In-Race {Formula 1} Strategy},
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

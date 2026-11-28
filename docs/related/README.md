# Related work read in full

PDFs stay local (gitignored); these notes are what the plan cites.

## Heilmeier 2022, TUM dissertation

*Simulation of Circuit Races for the Objective Evaluation of Race Strategy Decisions*,
A. Heilmeier. Submitted 14 Mar 2022, accepted 14 Sep 2022. mediatum node 1647512.
Local file: `heilmeier_2022_dissertation_1647512.pdf` (the author downloaded it; read
2026-10-12).

**What it is.** A toolchain built to *make* strategy decisions: racing line, lap-time
simulation, a lap-wise race simulation (RS) with Monte Carlo failures and FCY, and
three strategy sources. The sources are BSO (quadratic programme, no opponents), a
supervised "virtual strategy engineer" (VSE) trained on 2014–19 timing data, and an
RL VSE trained in the RS. Research questions (§2.5): how to design the RS, how to
parameterise it, and how to automate *opponents'* strategies "so that own race
strategy decisions can be evaluated objectively".

**Closest overlap with v5: §4.6.5 "Phase 3: After the Race"**, one worked example,
Leclerc at 2019 China:
* deterministic RS with the top six drivers only, refitted on the race's own data;
* the real strategy (stops L22/L42) is compared with BSO and RL-VSE plans (L14/L35);
* the simulated finish is P5 for the real strategy and P4 for BSO and RL-VSE;
* conclusion: "Leclerc could have performed better with an earlier pit stop".

The author warns this is "still subject to parameterization errors" and that "the
effects of one's actions on the other drivers' strategies are not taken into account".

**What it does not do** (which is the v5 gap):
* Whole-strategy comparison on one race, not per-decision grading over seasons.
* Hindsight: post-race parameters and the FCY that occurred. No ex-ante / hindsight
  split, no decision-vs-luck quadrant.
* One deterministic run for the verdict: no interval on the loss, no paired test, no
  multiplicity control, no model-robust bound.
* No validation against known errors or praised controls.
* No team scoring. Team strategy and game theory are listed as missing (§5.2).
* No wet races (§5.2). No pit-lane passing or shared-box model.
* No LLM component.

**Useful to v5.**
* Prior art to cite for "simulator-based post-race strategy evaluation". v5 does not
  claim it is first to re-simulate a race with another strategy. It claims the first
  calibrated, error-controlled, luck-separated grading of real in-race calls,
  validated on known cases.
* Its supervised VSE is a "typical team" policy, the same role as our C-typ
  continuation (plan §2.3).
* RL instability when the training field differs from the evaluation field (§5.2): a
  reason v5 keeps the full field in every world.
* The VSC/SC pit-window reasoning (§4.6.5) matches our position-aware SC/VSC test
  (D-70 item 2).

**Leads from its bibliography.**
* Aversa, Cabantous & Haefliger 2018, "When decision support systems fail: insights
  for strategic information systems from Formula 1", *J. Strategic Information
  Systems* 27(3):221–236, doi:10.1016/j.jsis.2018.03.002. A qualitative post-mortem of
  Ferrari's 2010 Abu Dhabi call. It is a precedent for "reviewing a real team call"
  as a research object. Cite in the introduction.
* Piccinotti, Likmeta, Brunello & Restelli 2021, "Online Planning for F1 Race Strategy
  Identification", ICAPS PRL workshop. Planning on the Heilmeier RS. Decision-making,
  not auditing.
* Heilmeier et al. 2020, *Applied Sciences* 10(12):4229 (Monte Carlo RS) and
  10(21):7805 (VSE). Already in plan §1 under TUM.

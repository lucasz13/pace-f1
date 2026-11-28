# PACE-F1 — Decision log

Append-only. Every entry records what was decided, why, and what it invalidates.
Repo convention (NEXT_ICML2027.md §9): no decision that changes a reported number
may be made without an entry here.

Entries D-01 to D-13 are back-filled on 2026-09-14 from the work already done;
they were previously recorded only in commit messages, code comments and the
manuscript. D-14 and D-15 are the new framing decisions from the ICML 2027
handoff.

---

## D-01 — Wet races are excluded by tyre choice, not by rainfall
**Date** 2026-08 · **Status** active

A session was originally flagged wet if any rainfall sample was recorded, which
excluded 26 races that ran dry throughout. The flag is now driven by tyre choice
(wet-compound share ≥ 0.10 or sustained rain ≥ 0.20 of the session).

**Effect** 46 → 19 wet races; +19.7% dry laps into the pace models. Invalidated
every result produced before it.

---

## D-02 — Traffic is modelled on the within-lap gap, not across the lap boundary
**Date** 2026-08 · **Status** active

The traffic model compared a car's time at lap L−1 with the car ahead at lap L,
so no gap ever fell inside the dirty-air window and the model never activated
(0.00% of laps). It now compares pre-time gaps within the lap.

**Effect** The traffic model was dead in all earlier results. Fixing it made
traffic v1 actively harmful, which forced the v2 redesign (proximity-scaled
dirty air, per-circuit overtaking difficulty, stochastic follow gap).

---

## D-03 — Keep the physically calibrated traffic level, not the one that ranks best
**Date** 2026-08-31 · **Status** active

Rank-ordering accuracy and overtaking realism trade off monotonically. The
configuration that best predicts finishing order has cars passing about three
times more often than reality.

**Rationale** A simulator in which track position is meaningless cannot support
counterfactual strategy claims. We accept ≈0.04 Spearman to keep realism.

---

## D-04 — Tyre inventory is raised to observed usage
**Date** 2026-09-09 · **Status** active

The standard 8/3/2 allocation made some drivers' actual plans illegal, so the
mask forced a deviation and the reference no longer scored zero.

**Effect** With this and D-05, the reference plan scores exactly 0.000 in all
1,592 evaluation episodes. Without them the pace-adjusted metric is not
well defined.

---

## D-05 — Focal drivers whose actual plan is illegal are excluded
**Date** 2026-09-09 · **Status** active

Drivers who retired before stopping, or who ran under a red-flag waiver, leave a
plan the simulator cannot execute. They remain in the field as rivals but are not
scored as focal cars.

---

## D-06 — Heuristics live in the planners, never in the action mask
**Date** 2026-09-09 · **Status** active

The mask enforces hard rules only: tyre inventory, two-compound reachability with
look-ahead, the final lap, and the pit-lane-closed hook. A minimum-stint
heuristic in the mask was breaking the reference invariant.

---

## D-07 — Report the five-seed mean, never the best seed
**Date** 2026-09-10 · **Status** active

Reporting the best of five seeds would have claimed +0.36 for the recurrent arm
whose five-seed mean was −0.26.

**Convention** Five seeds minimum for any final comparison, three for
exploratory sweeps; seed dispersion reported beside every mean.

---

## D-08 — Rivals follow a reactive rule over prior-season plan draws
**Date** 2026-09-10 · **Status** active, with a known scope boundary

Rivals draw a nominal plan per episode from the circuit's prior-season strategy
prior (leak-free) and bring the next stop forward under a safety car or a
credible undercut threat. The focal car is always excluded from the rule.

**Boundary** This is a hand-written opponent, not a learned or equilibrium one.
It must be named in the contributions section, not only in Limitations.

---

## D-09 — Episodes resume from the real end-of-lap-1 state
**Date** 2026-09-11 · **Status** active

Lap 1 carries a large share of race incidents and no strategy decision. Episodes
resume from the observed end-of-lap-1 state (order, gaps, lap-1 stops and
retirements, safety car).

**Effect** Templates lose most of their apparent edge (+0.15/+0.19 → −0.005/+0.023):
those gains came from the simulator's own lap 1, not from strategy.

---

## D-10 — Stay-out logit initialisation, not an entropy bonus
**Date** 2026-09-11 · **Status** active

Under the legality mask a uniform initial policy pits on three laps in four, so
"pit every lap" is the *starting* regime and 2 of 10 PPO seeds never escaped it.
Raising the entropy coefficient to 0.03 kept all five seeds there longer and that
batch was aborted. Initialising the stay-out logit at +4.0 (about three stops at
initialisation) removed the failure in all ten subsequent seeds.

---

## D-11 — Group-relative advantages over common random numbers (GRPO)
**Date** 2026-09-11 · **Status** active

The PPO critic explains only 0.1–0.5 of reward variance because outcomes are
world-dominated. GRPO scores a group of trajectories on one identical world
against the group mean, with no critic.

**Effect** Best arm at every budget; halves seed dispersion (±0.026 vs ±0.052)
and removes the collapse mode.

---

## D-12 — Simulator revised to v3b after a plan-conditional realism failure
**Date** 2026-09-12 · **Status** active · **Supersedes** the v2 traffic calibration

Gate C passed 4/4 on marginal outcome criteria while mispricing a safety-car pit
stop by more than two positions against real data (63 mid-race safety-car periods,
2018–24). v3b fixes the pace-gain/base split (base 0.005, pace gain 0.1646) and
the safety-car pit-loss discount (0.3), and widens the rival safety-car window to
14 laps.

**Effect** Every Gate C metric improved; the immediate safety-car moment now
matches (−1.79 against −1.78 real). The finish-line recovery remains
under-reproduced (−0.89 against +0.95) and is a documented structural limitation.
All pre-v3b RL numbers were re-run. The pool cache key now includes the
calibration version.

---

## D-13 — The peer (opponent-adjusted) reward is inert at its matching window
**Date** 2026-09-11 · **Status** active, informs the Stage 5 deferral

Matching rivals within 0.080 s of qualifying pace yields 1.2 peers per car and
moves the peer term by +0.03. Free-practice long-run pace is too noisy to match
on (median gap 1.29 s) and is used only as a gross-mismatch filter at 1.0 s.

---

## D-14 — The headline metric changes from mean gain to downside
**Date** 2026-09-14 · **Status** adopted, not yet implemented · **Source** NEXT_ICML2027.md §0

In a real pit wall one catastrophic call costs far more than a good call gains,
and the mean headroom above real teams is only 0.43 positions (2024) and 0.26
(2025) with every competent decision-maker inside a 0.06 band. Mean A is the
wrong summary and there is no room for a method to win on it.

**Decision** The paper reports the *distribution* of A and leads on left-tail and
error-frequency measures: CVaR@10 conditioned on finishing, P(A < −1), P(A < −2),
P(A > +1), and the paired per-world versions for the key contrasts.

**Consequence** The `spread` column is currently empty for every decision-maker
in `benchmark_results.json` and must be filled. Several completed results may
change character under this framing, in particular the safety-car pit reflex
(mean −0.563: uniform small loss or rare catastrophe?) and greedy versus sampled
imitation (−1.403 versus −0.131 from one model under two decoding rules).

---

## D-15 — Opponent information is positionally asymmetric and must be audited
**Date** 2026-09-14 · **Status** audit complete (C1), decomposition pending ·
**Source** NEXT_ICML2027.md §0, §3

The +0.170 positions attributed to supplying rival intentions is measured by
handing the planner *all* rivals' plans at once. That is not the structure of a
real race: a rival behind that has already pitted has revealed something, while a
rival ahead that has not pitted has revealed nothing.

**Decision** (a) Audit for leakage first, as tests rather than a report;
(b) decompose the information value by track position, by the fraction of matched
rivals that have already stopped, and by race phase; (c) replace the two-point
comparison with an information ladder L0–L4, where L3 (true plans revealed only
for rivals that have already pitted) is the realistic upper bound.

**C1 audit result, 2026-09-14: passed.** Nine tests in
`tests/data_contracts/test_information_leakage.py`, run against the production
environment configuration. No leak found; **no reported number changes.**
Verified:

- the focal observation is invariant to the rivals' future plans (property test
  over five randomised replacements at three race phases) and to the world's
  unrealised randomness;
- the focal car is always excluded from the reactive rival rule, and the
  pre-decision observation is reproducible from the pre-decision state alone, so
  a reaction fired during the lap cannot be seen before it happens;
- the closed-loop search's rival belief is a function of completed stops only,
  carries no past-due stop, and does not collapse mid-race — the defect worth
  0.14 positions is now a regression test;
- a control asserts the oracle rung genuinely does read the rivals' plans, so
  the ladder has a top.

The tests were themselves mutation-checked: three defects were injected and each
was caught. A first attempt at the observation test passed against an injected
leak by coincidence — a fixed replacement schedule left the leaked statistic
unchanged — so the replacement laps are now drawn at random and several draws are
checked. That near-miss is the reason the property is randomised.

---

## D-16 — Reward ablations and counterfactual attribution are deferred
**Date** 2026-09-14 · **Status** active · **Source** NEXT_ICML2027.md §5, user decision

Manuscript v0.6 §4.4 (OASV and the A0–A6 reward matrix) and §4.5 (historical
counterfactual attribution, locked case studies) are deferred to a second paper
and must not be started for the ICML 2027 submission.

**Rationale** Two independent results point the same way: the peer reward was
inert (D-13) and the rival-feature ablation was null (removing the neighbour and
undercut features costs nothing, +0.048, p = 0.16). Opponent-adjusted *reward* is
unlikely to move a quantity that is already ordinal and comparative. The user's
instruction on 2026-09-14 was to verify leakage first and revisit these later.

**Consequence** The draft still advertises both as planned work; the rewrite must
move them to future work.

---

## D-17 — The safety-car mechanism claim is withdrawn
**Date** 2026-09-14 · **Status** active · **Source** D1 sweep, NEXT_ICML2027.md §4.1
**Invalidates** the mechanism claim in manuscript v0.6 §3.7, §3.8 and conclusion 6

Manuscript v0.6 concluded that "what the learned policy has that the model-based
planners lack is a reaction to the safety car", resting on a conditional split
measured at a single simulator configuration (+0.101 on 2024, +0.146 on 2025
against the DP; +0.148 against the closed-loop search).

The D1 sensitivity sweep re-scored that split across a 3x3 grid of the
safety-car pit-loss discount {0.15, 0.30, 0.50} and a traffic multiplier
{0.5, 1.0, 2.0} scaling both overtaking parameters. Result:

| contrast | worlds | envelope across the grid | sign stable |
| --- | --- | --- | --- |
| GRPO − DP | all | [−0.234, +0.103] | no |
| GRPO − DP | calm | [−0.135, −0.079] | yes (negative) |
| GRPO − DP | safety-car | [−0.357, +0.251] | **no** |
| GRPO − search | safety-car | [−0.132, +0.303] | **no** |

Measured pass counts place the defensible traffic multiplier near 1.0–1.3
(real 27.6 passes per race; simulated 13.8 / 24.2 / 33.0 / 39.8 at multipliers
0.5 / 1.0 / 1.5 / 2.0). Restricting to the calibrated column does not rescue the
claim: GRPO − DP in safety-car worlds is −0.064, +0.109 and +0.017 at the three
discounts, flipping sign, with no cell significant.

**Decision** The safety-car mechanism claim is withdrawn. What survives is the
*overall* equivalence of the learned policy and the planners, which is robust
across the whole grid (|GRPO − DP| ≤ 0.115 in every cell with a defensible pass
count). The conditional decomposition is reported as an envelope with its sign
unresolved, not as a mechanism.

**Also withdrawn** The calm-race deficit is sign-stable on 2024 but did not
replicate on 2025 (+0.007), so it is not a general finding either.

**Validation** The sweep reproduces the headline at the adopted configuration
(+0.109 here against +0.101 there), so the disagreement is with the parameter
sensitivity, not with the measurement. Sweep power is 3 seeds x 2 worlds per
cell against 5 x 4 for the headline.

**Consequence** This is the second time a conditional result has failed to
survive scrutiny (the first being the rival-awareness ablation, D-15 context).
Both point the same way: effects of 0.1 positions are not resolvable in this
system against a finish MAE of 2.2. The paper should lead on the measurement
framework and the overall equivalence, and treat every conditional split as
exploratory. This strengthens the case for D-14's downside reframing, which
asks a question the data may actually be able to answer.

---

## D-18 — The lap-1 stop is taken from the plan, not the lap table
**Date** 2026-09-14 · **Status** active · **Source** A1 blocker check, NEXT_ICML2027.md §1

NEXT_ICML2027.md §1 requires the reference plan to score exactly zero on the
*training* seasons before any run that uses it as an advantage baseline. It did
not: 15 of 4,132 training reference replays deviated, all in 2018, 5 of them
finishing a position away from a reference they should have reproduced exactly.

Two independent defects, both rooted in the lap table and the stint table
disagreeing about opening-lap stops:

1. **Plan pointer left on a past-due stop.** The engine fires a planned stop only
   when `p_lap == lap`, so a pointer resting on an entry whose lap has passed
   never fires and never advances, silently dropping the remainder of the plan.
   The focal's pointer is now re-derived from the plan being passed on every
   `PitStopEnv._run` call. (The closed-loop search already did this; the
   environment did not.)
2. **Lap-1 compound taken from the lap table.** `lap1_state` fitted the compound
   recorded in the lap data, which for a handful of 2018 cars differs from the
   compound the stint-derived plan fits, or exists with no plan entry at all.
   The car then ran a tyre its own plan did not know about: it could exhaust an
   allocation needed later (the mask then blocking a planned stop) or complete
   the race on a single compound and be forced to stop by the two-compound rule.
   The plan is now authoritative for which compound a lap-≤1 stop fitted; the lap
   table remains authoritative for order, gaps, retirements and safety cars.

**Effect** Training-season reference replays are now exact: 0 of 4,132.
**No reported number changes.** The rule alters 32 of 2,140 cars (1.5%) in the
training seasons and **0 of 406 in each of 2024 and 2025**, so every published
evaluation result stands as reported. Full suite green (156 tests).

**Why it was not caught earlier** The invariant was only ever asserted on the
evaluation seasons, where modern timing data is self-consistent and the defect
is silent. It surfaced only when the ICML plan required the same guarantee on
the training seasons.

---

## D-19 — The reference baseline's advantage is world diversity per unit compute, not variance dominance
**Date** 2026-09-14 · **Status** active · **Source** A2 measurement, NEXT_ICML2027.md §1
**Amends** the workstream A claim as written in the handoff

NEXT_ICML2027.md §1 states the claim to be tested as: "a logged reference policy
replayed under the same random seed is a better advantage baseline than a learned
critic or a group mean." Measured on identical data (one fixed policy, 1,592
worlds, 8 sampled trajectories per world):

| estimator | advantage variance | ratio to raw |
| --- | --- | --- |
| raw (no reference, no baseline) | 31.95 | 1.000 |
| reference | 6.80 | 0.213 |
| group mean | 2.20 | 0.069 |
| reference + group | 2.20 | 0.069 |

Corr(R_pi, R_ref) across worlds is 0.925 (median 0.934 per race, range
0.864–0.987), and the world component accounts for about 92% of return variance
(31.2 against 2.5 within-world). The premise — that this environment is
world-dominated — is strongly confirmed.

The claim as stated is **not supported against the group mean**. The group
baseline removes 93% of the variance against the reference's 79%, and combining
the two is *algebraically identical* to the group baseline alone: subtracting a
per-world constant and then the within-group mean leaves the group term
unchanged. The reference is only a better baseline than a raw return and than a
critic (explained variance 0.1–0.5, §3.5c).

**Amended claim** The reference's advantage is not variance reduction per sample
but **variance reduction per distinct world**. A group baseline requires G
trajectories on the same world, so at a fixed simulation budget it sees G times
fewer worlds; the reference works at G = 1 and costs one extra replay per world.
The question is therefore whether, at matched simulation budget, many worlds with
a reference baseline beats few worlds with a group baseline.

**Consequence** This must be settled by the sample-efficiency curves (A2's fourth
bullet) run at matched *simulation* budget rather than matched gradient steps,
not by the variance table. Until then the method claim is unproven. The synthetic
study (A3) should sweep G as well as rho, since G = 1 is exactly where the
reference is the only option available.

---

## D-20 — The logged reference is a control variate of last resort, and its quality is irrelevant
**Date** 2026-09-14 · **Status** active · **Source** A3 synthetic study
**Completes** the amendment begun in D-19

The synthetic resource-timing environment (`scripts/synthetic_baselines.py`)
dials the world-dominance ratio rho directly. Final policy quality, 8 seeds,
matched rollout budget, 0 is optimal and a random policy scores −0.331:

| rho | raw | critic | reference | group (G=8) |
| --- | --- | --- | --- | --- |
| 0.00 | −0.0355 | −0.0365 | −0.0391 | −0.0363 |
| 0.50 | −0.0389 | −0.0400 | −0.0391 | −0.0363 |
| 0.80 | −0.0435 | −0.0429 | −0.0391 | −0.0363 |
| 0.92 (F1) | −0.0501 | −0.0505 | −0.0391 | −0.0363 |
| 0.98 | −0.0620 | −0.0633 | −0.0391 | −0.0363 |

**Confirmed.** The predicted crossover is exact. Raw and critic degrade
monotonically as the world takes over (−0.036 to −0.062) while both
world-differencing estimators are flat in rho, because they remove the world
term identically at every rho. The crossover sits near rho = 0.5 and F1 is at
0.92, well inside the regime where world-differencing wins. This is the
generalisable form of the claim and it holds.

**Two findings the plan did not anticipate.**

1. **The reference policy's quality does not matter at all**: good, mediocre and
   poor logged policies give −0.0391, −0.0384 and −0.0393. The reference enters
   as a per-world constant, so its quality shifts the advantage by a constant
   that normalisation removes. What a logged policy contributes is that it
   *shares the world*, not that it is good. This answers the reviewer question
   the plan anticipated ("what if the logged policy is weak?") more strongly
   than hoped: weakness is irrelevant.
2. **A group baseline at G = 2 already dominates the reference** (−0.0372 against
   −0.0391, and better still at larger G). Pairing two policy rollouts on one
   world costs one rollout per sample; the reference costs two. So whenever the
   simulator can re-roll a world under different actions — which common random
   numbers make free, in F1 as in the synthetic environment — the reference is
   dominated.

**Amended claim, final form.** The contribution is the *world-differencing
principle*, not the logged reference specifically: in world-dominated episodic
tasks, differencing against anything that shares the world beats a learned
critic, and the advantage grows with rho. The logged reference is the member of
that family to reach for when a world **cannot** be re-rolled but a trajectory
through it was recorded — logged clinical or operational decisions, where the
environment is not resettable. In F1 the group baseline is the right choice, and
the measured equality of `ref+group` and `group` (D-19) is the same statement.

**Consequence for the paper** Workstream A should be written as the rho result
plus the two findings above, with F1 as the applied instance that *locates*
rho rather than as the demonstration that the reference wins. Do not claim the
reference beats a group baseline; it does not.

---

## D-21 — The reference return is unnecessary for training; the group baseline is what works
**Date** 2026-09-14 · **Status** active · **Source** A2 matched-budget runs
**Closes** workstream A; settles the open question left by D-19

D-19 amended the reference claim to a world-diversity argument: the group
baseline needs G trajectories per world, so at matched budget the reference
should see G times more distinct worlds. Three arms at 3M steps, 3 seeds, matched
wall clock (~2,300 s each), scored on 2024:

| arm | A | seeds |
| --- | --- | --- |
| reference return, G = 1, no baseline | +0.055 ± 0.128 | +0.19, +0.03, −0.06 |
| **raw return, group baseline G = 16** | **+0.383 ± 0.110** | +0.26, +0.47, +0.42 |
| reference return + group baseline G = 16 | +0.322 ± 0.083 | +0.37, +0.23, +0.37 |

**The world-diversity hypothesis is refuted.** More distinct worlds does not
compensate for a weaker baseline: the reference-only arm is seven times worse
than the group arm and its seeds straddle zero. And the raw-return arm, which
never replays the reference at all, matches or beats the arm that does — as the
algebra in D-19 predicted, since the reference enters as a per-world constant
that the group mean then removes.

**Practical consequence.** The reference replay at every training reset is
unnecessary. Dropping it removes one full race simulation per episode, roughly
halving training simulation cost, with no loss in final quality. The reference
remains required for *evaluation*, where it defines the pace-adjusted metric.

**Final statement of the contribution.** World-differencing is what matters, and
a group of trajectories on one common-random-number world is the way to get it.
The logged reference is a weaker member of the same family whose niche is
settings where a world cannot be re-rolled (D-20). Workstream A should be written
as that principle, with the F1 environment locating rho at 0.92, and with this
negative result stated plainly rather than omitted.

---

## D-22 — The information ladder is not monotone: a wrong opponent model is worse than none
**Date** 2026-09-14 · **Status** CONFIRMED at the converged search budget (see D-25)
**Source** C3 ladder

Five rungs of rival information given to the closed-loop search, R = 32, 2024,
1,592 episodes each:

| rung | rival information | A |
| --- | --- | --- |
| L0 | none — rivals treated as static | **+0.515** |
| L1 | prior draws, unconditioned | +0.237 |
| L2 | belief conditioned on completed stops | +0.372 |
| L3 | true plans revealed for rivals that have pitted | +0.216 |
| L4 | true plans for all rivals (oracle) | **+0.543** |

The ladder is **not monotone in information**. Assuming no opponents at all is
nearly as good as the oracle and much better than any partial model of them.

**Mechanism, hypothesised.** The rollouts exist to *rank* the focal car's
candidate actions, not to forecast the race. A rival model that is wrong adds
variance to every candidate without adding accuracy, corrupting the ranking; a
model that is absent adds no variance at all; a model that is right adds
accuracy. So the cost of misspecification can exceed the value of partial
information.

**Status: provisional.** L1 and L3 are single implementations, and the belief
defect found earlier (worth 0.14 positions) showed how sensitive this family is
to specification. The non-monotonicity must survive the D2-style envelope before
it is claimed. If it does, it materially reframes the +0.170 information-value
result: that number is the gap between a *particular wrong* model and the oracle,
not the value of the information as such.

---

## D-23 — The learned policy matches a *bounded* search, not a well-resourced one
**Date** 2026-09-14 · **Status** active · **Source** D2 budget sweep, D3 frontier
**Amends** manuscript §3.7 finding 1

The headline comparison scored the closed-loop search at 32 futures per candidate
action, chosen because 8 was visibly noise-driven. The budget sweep shows 32 is
far from converged:

| futures per action | A | stops | race continuations per episode | wall s (14 workers) |
| --- | --- | --- | --- | --- |
| 8 | −0.057 | 2.38 | 403 | 894 |
| 32 | +0.372 | 2.02 | 1,312 | 677 |
| 128 | +0.472 | 1.85 | 5,018 | 1,028 |
| 256 | +0.492 | 1.79 | 10,012 | 1,382 |

Quality rises monotonically with budget and is still rising at 256. The envelope
over reasonable implementations is [−0.057, +0.492] and the learned policy
(+0.427) sits **inside** it, matching a search at roughly 64–128 futures.

**Amended claim.** "Under matched information the learned policy and the
closed-loop search are statistically indistinguishable" is true only at the
search budget we happened to pick. The defensible statement is: the learned
policy is equivalent to a search given ~64–128 futures per decision, roughly
2,500–5,000 race continuations per episode, while itself costing one forward
pass of a two-layer network per lap (~57 per episode); a search given 256
futures exceeds it. This is a compute–quality claim with both axes measured,
which is what §5 admitted was missing, and it is weaker and more honest than the
equivalence originally reported.

**Consequence for D-22.** The information ladder was run at 32 futures, i.e. in
the under-resourced regime. Its non-monotonicity may be a low-budget artifact:
the `none` rung has the lowest rollout variance and so should suffer least from a
small budget. D-22 stays provisional and must be re-run at 128 before any claim.

---

## D-24 — A loss-averse objective does not move the tail
**Date** 2026-09-14 · **Status** active · **Source** B4

B2 established that the downside, not the mean, is where decision-makers
separate, and B3 that the tail can contradict the mean. B4 asked whether
optimising for it helps: the same pace-adjusted value with losses weighted twice,
evaluation unchanged so the arms stay comparable. Both arms GRPO 3M, 5 seeds:

| arm | A | CVaR worst decile | P(A < −2) | P(A > +1) |
| --- | --- | --- | --- | --- |
| absolute (control) | +0.355 ± 0.048 | −4.303 | 0.066 | 0.182 |
| loss-averse, k = 2 | +0.379 ± 0.051 | −4.151 | 0.063 | 0.184 |

Nothing moves. The mean difference is +0.024 (Welch p = 0.47) and the tail
improves by 0.15 positions of CVaR and 0.3 percentage points of serious-error
rate — well inside seed noise.

**Reading.** This is what the rest of the study predicts. The agent controls
about 8% of outcome variance (rho = 0.92, D-19/D-20), so the left tail is
populated by worlds — a safety car at the wrong moment, a retirement — rather
than by recoverable decisions. Re-weighting the objective cannot buy tail
improvement that the action space does not contain. The downside framing (D-14)
remains the right way to *report* these systems, because it separates them where
the mean does not; it is not a lever the policy can pull.

**Consequence** B4 is closed as a null result and should be reported as one. Do
not pursue CVaR-style objectives further for this environment.

---

## D-25 — The "value of rival intentions" is the cost of a wrong model, not the value of information
**Date** 2026-09-14 · **Status** active · **Source** C3 ladder re-run at 128 futures
**Confirms** D-22 · **Reframes** manuscript §3.7 finding 3 and the headline +0.170

The ladder was re-run at 128 futures per candidate action, the converged budget
established by D-23. The non-monotonicity is not a low-budget artifact; it is
sharper:

| rung | rival information | A at 32 | A at 128 |
| --- | --- | --- | --- |
| L0 | none — rivals static | +0.515 | **+0.625** |
| L1 | prior draws, unconditioned | +0.237 | +0.452 |
| L2 | belief conditioned on stops | +0.372 | +0.472 |
| L3 | true plans for rivals that have pitted | +0.216 | +0.405 |
| L4 | true plans for all (oracle) | +0.543 | **+0.649** |

Paired per world at 128 futures (n = 1,592):

| contrast | difference | p |
| --- | --- | --- |
| oracle − no model | +0.024 | 0.52 |
| oracle − conditioned belief | +0.177 | 2×10⁻⁵ |
| **no model − conditioned belief** | **+0.153** | **1.6×10⁻⁴** |
| revealed − belief | −0.067 | 0.12 |
| belief − prior | +0.020 | 0.63 |

**Three statements, all significant or clearly null.** Assuming rivals are static
is statistically indistinguishable from an oracle that knows every plan. Every
partial model is significantly worse than both. The three partial models are
indistinguishable from each other.

**What this does to the headline.** The +0.170 reported as "the value of knowing
the rivals' nominal plans" is the oracle-minus-belief contrast. Since
oracle-minus-nothing is zero, that number is **not** the value of the
information: it is the cost of carrying a wrong opponent model, which the oracle
happens to remove by being right. A planner that simply ignores its opponents
recovers the same benefit for free.

**Mechanism.** The rollouts rank the focal car's candidate actions rather than
forecast the race. A wrong rival model perturbs every candidate's estimated
outcome with errors that do not cancel across candidates, corrupting the ranking;
no model perturbs nothing; the true model perturbs correctly. Misspecification
cost can therefore exceed information value, and here it does.

**Consequences.** (a) §3.7 finding 3 must be rewritten: the claim "knowing the
opposition's intentions is worth more than any difference between decision rules"
is withdrawn. (b) C4 (amortised rival-intention inference) is pointed at a gap
that does not exist — the L2→L4 gap is a modelling artifact, not recoverable
value — and should not be run. (c) This is the study's third independent instance
of a conditional or mechanistic story failing under scrutiny, after the
rival-feature ablation and the safety-car mechanism.

---
---

# PACE-F1 v2 — event-resolved decision support

Decisions D-26 to D-33 accompany `PACE_F1_v2_PLAN.md` (prepared 2026-09-15),
which supersedes `NEXT_ICML2027.md` and manuscript v0.8 §4. D-27 and D-28 are
additions beyond a renumber of the plan's §7 list, and both must be in place
before any A3 outcome column is read.

---

## D-26 — The primary question becomes decision support at event resolution
**Date** 2026-09-15 · **Status** active · **Supersedes** D-14 to D-25 as the headline

The project's question changes from "can a policy pit better" to "when does a
strategic decision have leverage, and what is the right call in the one window
that matters". Three v0.8 results force it: the pit-timing lever is nearly
exhausted (every competent decision-maker within 0.06 positions of every other),
the median effect of any decision-maker is exactly zero, and the only place with
large repeatable stakes is neutralisation. The product is an abstaining advisor,
silent by default.

The RL-policy program is retired from the headline and kept as one baseline row
each. The information ladder becomes one paragraph justifying the rivals-static
configuration. The advantage-baseline study is dropped from this paper.

---

## D-27 — Disclosure, REVISED: the pooled safety-car effect was an artefact
**Date** 2026-09-15, revised 2026-09-16 · **Status** active · **Type** disclosure, not a result
**Revision** the +0.95 is withdrawn; see D-36 for the mechanism and the table below

> **Revised value.** On the same universe, with the "before" position taken at
> flag publication rather than at the end of the preceding lap, damage and
> weather stops separated from strategic ones, and parked cars excluded, the
> effect at the flag is **−0.176 (95% CI −1.004 to +0.651)** and at restart+5
> **−2.051 (−2.726 to −1.375)**. The original +0.95 arose because the
> pre-incident position credits every survivor with the places of cars the
> incident itself removed.
>
> **Process, stated plainly.** The amended D-28 was confirmed, then the G1
> addendum fixed the thresholds and the power branch, then outcomes were read —
> in that order. But the convention error was found *after* P1–P4 had first been
> read, not before: the first run used `classified_position`, P1 did not resemble
> the prior, and reproducing D-27 to explain that is what surfaced the
> pre-incident convention. The correction was then verified on the D-27 universe
> alone, and it is definitional rather than fitted — it reproduces the prior when
> the prior's conventions are adopted and moves it when they are not. It was not
> selected to produce a preferred answer, but it was not pre-specified either,
> and the paper must say so.

During the Gate C v3b simulator work (D-12), and before the v2 design existed,
the pooled real-data effect of pitting under a safety car was measured:

> **+0.95 positions at the flag and −1.78 at restart+5**, on dry mid-race
> safety-car periods from 2018–2024, safety car only, with no matching on
> stop-due status or on timing. **63 periods identified**; the flag contrast is
> computed on the **58** periods with both a pitter and a stayer present, the
> restart+5 contrast on **51**. Source: `artifacts/policies/sc_pit_realism_real.csv`
> (1,173 car-period rows), from the inline real-data analysis run during Gate C v3b.

That analysis was exploratory and its purpose was simulator validation, not
strategy inference. It is **not** a pre-registered finding and must never be
reported as one. The paper reports it as *previously observed*, states that it
motivated the v2 design, and uses it as the prior for the anticipatory decision.

Everything pre-registered in D-28 was chosen so that none of it re-tests that
number on the data that produced it.

---

## D-28 — Pre-registration for A3 (AMENDED, CONFIRMED 2026-09-15)
**Date** 2026-09-15 · **Status** **confirmed by the author 2026-09-15; this is the binding pre-registration**
**Supersedes** the provisional D-28 of the same date

Outcome freeze is now governed by item F: A3 outcome columns stay sealed until
the G1 addendum (threshold values, P3 power branch) is logged. A1 proceeds.

Four tests. Estimators, outcomes, directions and threshold *rules* are fixed
here; threshold *values* are outcome-blind and frozen at G1 close (item D).
Sample sizes are counts of mid-race neutralisation periods already in the silver
tables; no outcome column was read to obtain them.

| id | test | universe | periods | car-rows | role |
| --- | --- | --- | --- | --- | --- |
| **P1** | pooled effect on seasons never in the 63 | dry mid-race SC, 2025–2026 | 10 | ~203 | **descriptive** |
| **P2** | does the effect exist for virtual safety cars | dry mid-race VSC, all seasons | 76 | ~1,533 | test |
| **P3** | contrast: short vs long `time_to_commit` among stop-due cars | dry mid-race SC+VSC | 139 | ~2,790 | test or estimation (item B) |
| **P4** | does the effect exist in wet races | wet mid-race SC+VSC | 25 | ~493 | **descriptive** |

**Outcome** Position relative to matched cars at the flag (primary) and at
restart+5 (secondary), plus points. **No family-wise correction across P1–P4**:
each test has one primary outcome and one primary estimator, and they answer
separate questions rather than jointly testing one hypothesis.

**Estimators, per test.** P1 and P4: the raw within-period pitters-minus-stayers
mean, which is the D-27 estimand; a doubly-robust model cannot be fitted on 10
periods. P2 and P3: doubly-robust primary, with raw and inverse-probability
weighted reported as secondary. **Propensity model, fixed now:** logistic, main
effects only of tyre age, stops taken, `stop_due_proxy`, position band, gap
ahead, gap behind and `time_to_commit`; no interactions.

**Direction** P2 and P3 two-sided. P1 and P4 are descriptive and carry no test.

### Item A — P1 and P4 are descriptive, not gates

The consistency rule proposed in the provisional version cannot fail at these
sample sizes. With the measured per-period difference sd of 3.811, P1 would need
a point estimate below −1.78 (t-based) or −1.41 (normal-based) before its
interval could exclude +0.95 — a reversal larger in magnitude than the effect
itself. P4 at n = 25 needs −0.62. A rule that cannot fail is not a gate.

P1 and P4 are therefore reported as point estimate with 95% interval and no
pass/fail verdict. **G3a is deleted. Every kill criterion depending on P1 or P4
is removed.**

### Item B — P3 power is unknown until G1, with a pre-committed fallback

The provisional power table treated P3 as a mean when it is a two-arm contrast
among stop-due cars, so its 0.83 was wrong. Corrected specification:

- The estimand is the **difference** between arms, not 0.95.
- The standard error is `sd · √(1/n₁ + 1/n₂)` on the filtered sample.
- The `sd` input is the **within-period residual** car-level sd, not the
  per-period difference-of-means sd. Measured on the D-27 data these are 4.272
  and 3.811 respectively for the flag outcome; using the latter would repeat the
  same class of error.

P3's power row is **unknown until G1 cell counts exist**. At G1, before any
outcome column is read: count periods and car-rows per arm, then compute power
for a 0.5-position difference at α = 0.05.

- **power ≥ 0.5** → P3 remains a two-sided test and G3b remains a gate.
- **power < 0.5** → P3 becomes estimation-with-intervals, **G3b is deleted**, and
  the advisor is built on the effect surface with abstention wherever the
  interval is wide, as §4.3 already specifies.

This fallback is pre-committed now. Which branch fired is logged in the G1
addendum.

### Item C — see Estimators above (fixed per test; propensity model specified)

### Item D — thresholds are outcome-blind rules, values frozen at G1

- `time_to_commit` split: the **median among stop-due cars at first yellow**.
- `stop_due_proxy` cut: the **top tertile**.
- Optional physical anchor for the timing split: a stated quantile of the A1
  reaction-latency distribution (§2.6), used if A1 delivers it.

Realised values, and which timing split was used, are logged as a D-28 addendum
at G1 close. (The provisional version contained no numeric 0.8 or 20 s
thresholds, so there is nothing to delete; the rules above are adopted as the
only specification.)

### Item E — the n reconciliation, resolved

Both numbers were right and described different things. From
`artifacts/policies/sc_pit_realism_real.csv` (1,173 car-period rows), produced
by the inline real-data safety-car analysis during Gate C v3b:

| quantity | value |
| --- | --- |
| SC periods identified | **63** |
| periods with both arms present, flag outcome | **58** → effect **+0.9475**, p = 0.0634, per-period diff sd **3.811** |
| periods with both arms present, restart+5 outcome | **51** → effect **−1.7762**, p = 4.06×10⁻⁷, sd 2.177 |

The sd used in the power derivation (3.811 from n = 58) was therefore correct
and needs no recomputation. **D-27 is corrected to read "63 periods identified,
58 contributing to the flag contrast, 51 to the restart+5 contrast."**

**P2 power at both effect sizes**, as requested: 0.57 at the full SC effect of
0.95, and **0.19 at half that effect (0.475)**, which is the more plausible prior
for VSC since the field bunches less. P2 is therefore well powered only if the
VSC effect is close to the SC effect; a null P2 will be reported as
uninformative rather than as evidence of absence.

### Item F — what the outcome freeze covers

Frozen: the position and points outcomes relative to matched cars, for P1–P4.
Not frozen, and permitted before confirmation: the track-status sequence
(yellow → VSC → SC), which the escalation model reads; event timing; car state;
and the pit-decision timestamps used to define treatment.

### Gates

- **G3a — deleted** (item A).
- **G3b** — P3 significant and in the direction that a shorter `time_to_commit`
  among stop-due cars favours committing. **Conditional on the item-B power
  branch**; deleted if power < 0.5.
- Neither gate re-tests the 2018–2024 dry safety-car mean.

### Kill criteria

- P3 null (when it is a gate) → drop the anticipatory advisor; keep only the
  post-declaration decision.
- Escalation unpredictable from first-yellow features, **AUC < 0.65** → drop the
  anticipatory case regardless of P3. Rationale: below that threshold the model
  is barely above base rate, so the advisor would abstain nearly always and the
  anticipatory branch would carry no content.
- **No kill criterion depends on P1 or P4.**

**Status** CONFIRMED 2026-09-15. The remaining seal is the G1 addendum: no A3
outcome column is read until threshold values are frozen and the item-B power
branch is logged. A1 proceeds now.

## D-29 — Decision points are event-triggered
**Date** 2026-09-15 · **Status** active

A decision point exists for a car when a race-control message or track-status
change is published, when the car is within W ≈ 30 s of its pit-commit point
during a neutralisation or status change, when a planned stop is within K laps
and the car is within W seconds of commit, or when a rival within G seconds has
entered the pit lane. A ≤5 s poll is acceptable as the implementation clock;
evaluation happens only at decision points. Between them the advisor does
nothing and is not scored.

---

## D-30 — The neutralisation call is validated on real outcomes first
**Date** 2026-09-15 · **Status** active

Primary validation is matched real outcomes on held-out 2025–2026. The simulator
is a secondary check, and its safety-car parameters are always swept over the
v0.8 §3.10 grid rather than reported at a point estimate, because the residual
misspecification there (post-restart recovery −0.89 simulated against +0.95 real)
is larger than every effect in the v0.8 paper. Nothing is ever tuned on
2025–2026.

---

## D-31 — Opponent modelling is out of scope
**Date** 2026-09-15 · **Status** active · **Evidence** D-25

Rival pit-ins enter only as observed state features. The search invoked at high
leverage runs with rivals static, which D-25 established is statistically
indistinguishable from an oracle given every rival's true plan (+0.024, p = 0.52)
and significantly better than any partial opponent model.

---

## D-32 — Practice-session evidence is no longer a claimed contribution
**Date** 2026-09-15 · **Status** active

H1 and H2 move to an appendix. The pace model is an instrument, not a finding.
The title "From Practice Pace to Strategy Regret" is retired.

---

## D-33 — Wet races enter through a two-tier feature set
**Date** 2026-09-15 · **Status** active

Rather than making the dry pipeline wet-capable, the feature set is tiered.

**v0.8 components that exclude wet by construction**, and are therefore barred
from the A3 primary model: the dry scope filter, the pace posteriors, the
DP-window stop-due indicator, two-compound legality, and the simulator itself.
A1 and A3-core need none of them.

- **A1** ingests all 183 races from the raw timing tables, bypassing the dry
  filter entirely.
- **A3 primary** uses core-tier features only: all timing-derived and defined in
  every race, with `stop_due_proxy` — tyre age relative to the circuit-season
  median stint length for that compound, computed from stints completed strictly
  before `t` — replacing the DP indicator.
- **Extended tier** (pace deficit, DP stop-due) becomes a dry-only sensitivity
  analysis, never the primary estimate.
- **Weather stops** (slick to intermediate and the reverse) are tagged
  `stop_kind = weather`, kept in the dataset, and excluded from the A3 primary
  estimate: pitting for intermediates under a yellow is a weather decision
  confounded with the neutralisation decision.
- **A2 leverage measurement stays dry**, because it runs in the simulator.
- **G1 reports wet and dry coverage separately.**

---

## D-34 — The 2018 Italian GP exclusion is confirmed correct; its reason is now verified
**Date** 2026-09-15 · **Status** active · **Corrects** the first draft of this entry
**Author correction** applied 2026-09-15

**The first version of this entry was wrong.** It claimed the 2018 Italian Grand
Prix race had been lost silently in normalisation, and inferred that the cache
was "complete" from file presence and size. The exclusion was in fact documented
in `data/manifests/known_unavailable.yaml` (`2018_14_R`, "source timing feed
corrupt; FastF1 'Failed to load timing data'") and stated in v0.8 §2.1. Nothing
was silent. File presence and size do not establish parseability and must never
again be used to assert it.

**Verification, run 2026-09-15.** Loading the session from cache reproduces the
recorded failure exactly:

```
core     INFO     Processing timing data...
logger   WARNING  Failed to load timing data!
core     WARNING  Failed to add first lap time from Ergast for drivers: [...19 drivers...]
>>> session.laps
fastf1.exceptions.DataNotLoadedError
```

The manifest reason is **confirmed, not wrong**. The corpus counts stand at
912 of 918 sessions and **183 races**; nothing in v0.8 needs correcting, and the
v1 refit question does not arise.

**What the race does still provide.** The failure is confined to the timing and
lap data. `track_status_data`, `race_control_messages`, `session_info` and
`weather_data` all parse, so the race yields a valid event stream — a yellow at
1135 s escalating to a VSC at 1177 s and then a safety car at 1357 s, a textbook
escalation sequence of exactly the kind A1 exists to measure.

**Consequences, by aim.**

- **A1** keeps the race for the *event* timeline and the escalation base rates,
  which need only the status stream. Its coverage is therefore 184 races for
  event-level work and 183 for anything lap-derived, and G1 reports the two
  separately alongside the wet/dry split.
- **A3 excludes it entirely.** Treatment is defined by pit-decision timestamps
  and the outcome by finishing position, both of which come from the lap table.
  So it cannot enter P2 or P3 despite containing a mid-race VSC and safety car,
  and **the D-28 period counts are unchanged**. It never touched the D-27 pooled
  count, which was dry-SC-only from the lap tables.
- **A2** is unaffected; it runs in the simulator, which needs the pace model.

**The real lesson, and it is not the one first drawn.** The gap was logged; its
*reason* was never verified. A manifest entry is a claim about the data, and an
unverified claim is indistinguishable from a correct one until something forces
the test.

Writing that test produced a second finding. The first version checked the two
stated causes separately, asserting that a "cancelled" session has no cached
timing. It failed: three sessions documented as cancelled — Styrian 2020 FP3,
Eifel 2020 FP1, Russian 2021 FP3 — each hold a full set of eight cache objects,
and loading each yields no laps, exactly like the 2018 race documented as
corrupt. **The cache cannot distinguish cancellation from corruption**: both
present identically. So `reason` is documentation that the data cannot
adjudicate, and the only checkable claim is unavailability itself.

`tests/data_contracts/test_manifest_gaps.py` now asserts what is checkable:
every manifest entry yields no laps; every documented gap is genuinely absent
from silver; and no cached race is missing from silver without a manifest entry,
which is the undocumented loss the first draft of this entry wrongly believed it
had found.

**Disclosure wording** for the paper: the race is "below the resolution of every
reported effect", not "cannot alter a conclusion".


---

## D-35 — Instantaneous state replaces lap-end state; matching moves to gaps in seconds
**Date** 2026-09-15 · **Status** active · **Amends** D-28 covariate definitions
**Prompted by** the position artefact reported during A1

The first event table took `position` from the car's last completed lap, so two
cars on different laps could report the same value. `gap_ahead`, `gap_behind` and
`time_to_commit` shared the defect: all four are lap-end quantities being used as
instantaneous ones. They are fixed from one source rather than patched apart.

**Source adopted: the live timing stream**, cached per session inside
`_extended_timing_data` and normalised by `pace_f1.data.timing` into
`timing_position_stream.parquet` — 4.41 M updates over all 184 races, carrying
position, gap to leader and interval to the car ahead on the session clock.
Measured cadence is 3.9 s per car and **every season 2018–2026 has it**, so the
X/Y centreline projection is not needed for position or gaps (it remains needed
for `time_to_commit`), and the coarse-season fallback specified as a third
option is not built. Nothing was downloaded.

**Three feed defects found and handled.**

1. *Duplicate timestamps*: 0.15% of (car, instant) pairs carry two positions, the
   feed republishing a change; the later record is kept.
2. *The leader's gap is not a gap*: for P1 the same field carries `LAP n`, the lap
   number, which a naive parse turned into "26 laps down" for the race leader.
3. *Stale updates*: a retired car's last record persists, so a forward fill placed
   cars that had stopped 40 minutes earlier in the middle of the order.
   `order_at` now reports `update_age_s` and drops records older than 120 s.

**Cars not in the live order are excluded from the event table.** 375 rows, 92%
of which had already taken their final lap. A retired car cannot pit or stay out,
so it is not a decision-maker; carrying it with a stale position was what created
the duplicates. Result: **0 of 203 events now contain a duplicated position**,
against effectively all of them before, and every position comes from the stream.

**Covariate amendment to D-28.** Matching uses **gaps in seconds as primary**
(`gap_ahead_s`, `gap_to_leader_s`) with **position band as a secondary
specification** reported alongside. The reason is mechanistic: what makes a stop
under neutralisation cheap is the time gap relative to the pit loss, which is
continuous, and position band is a discretisation of that same information
contaminated with race-context effects on the outcome. Both are reported; they
must agree, and disagreement is itself reportable.

Coverage in the rebuilt table: position, `gap_ahead_s` and `gap_to_leader_s`
complete at 1.000; `tyre_age` 0.987; `lap_frac` 0.990; `stop_due_proxy` 0.938.

**One caveat to carry into A3.** The gap is measured at the flag, which is the
correct decision time, but a safety car bunches the field during the event, so
the gap that determines the realised cost of the stop is not the gap the team
decided on. The decision-time value is the right conditioning variable; the
realised one is not available to the decision-maker and must not be substituted.

**Contract tests** (`tests/data_contracts/test_timing_order.py`, 6 passing):
position unique per car per instant; the order is a permutation at sampled
instants; `order_at` never reads the future; agreement with lap-end position at
lap boundaries above 80%; gap-to-leader rises with position; and cars in the pit
lane remain in the order.

---

## D-28 addendum — G1 close: thresholds frozen, P3 power branch fired
**Date** 2026-09-15 · **Status** binding · **Required by** D-28 items B and D
**Effect** the A3 outcome freeze lifts once this is logged

G1 is met. Its inputs were computed with no outcome column read.

### Threshold values, frozen here

| rule (fixed in D-28) | realised value |
| --- | --- |
| `stop_due_proxy` cut, top tertile | **0.9362** |
| `time_to_commit` split, median among stop-due cars | **45.16 s** |
| physical anchor available from A1 (reaction latency p25 / median) | 92.0 / 136.2 s |

The median-among-stop-due rule is used for the timing split. The A1 reaction-latency
anchor was available but is **not** used: it measures how long teams took to reach
the pit lane, which is a different quantity from how long a car had before its
commit point, and the two differ by a factor of three. Logged as required.

### P3 power branch: ESTIMATION

P3 universe after D-33's exclusions (dry, mid-race, SC and VSC, weather stops
removed): 2,996 car-rows over 163 events. Restricted to stop-due cars with a
`time_to_commit` value: 838 rows over 126 events, splitting

| arm | stayed | pitted |
| --- | --- | --- |
| short `time_to_commit` | 171 | 248 |
| long `time_to_commit` | 170 | 249 |

P3 is a difference-in-differences — the effect of pitting among short-timing cars
minus the same among long-timing cars — so its standard error compounds over four
cells rather than two. Using the within-period residual car-level sd of 4.272
(D-35), the standard error is 0.601 and

> **power to detect a 0.5-position difference = 0.132.**
> Minimum detectable effect at 80% power = **1.69 positions**.

That is below the 0.5 threshold pre-committed in D-28 item B, so the fallback
fires exactly as written:

- **P3 becomes estimation-with-intervals, not a test.**
- **G3b is deleted.**
- The advisor is built on the effect surface with abstention wherever the
  interval is wide, per §4.3.

Worth stating plainly: the minimum detectable effect, 1.69 positions, is larger
than the pooled effect that motivated the whole design (+0.95). No timing
contrast of a plausible size could have been resolved here. Discovering that
before reading outcomes is the entire purpose of computing power first.

### G1 coverage, wet and dry separately (D-33)

| stratum | events | car-rows | races | `time_to_commit` coverage |
| --- | --- | --- | --- | --- |
| dry SC | 80 | 1,456 | 60 | 0.889 |
| dry VSC | 83 | 1,540 | 62 | 0.908 |
| wet SC | 18 | 310 | 10 | 0.945 |
| wet VSC | 10 | 181 | 7 | 0.945 |
| **all** | **203** | **3,691** | **102** | **0.904** |

Event-level status coverage is 184 of 184 races, spanning 2018–2026.

### G1 criteria

1. **Event-level table with leak invariants green** — met. 43 data-contract tests,
   including that no outcome column is present, that car state precedes the flag,
   and that the order never reads the future.
2. **Pit-commit geometry with reported margin uncertainty** — met with a stated
   limitation. 98 of 102 event-races solved; entry at 95.3% of the lap; margin
   uncertainty is the divergence spread, median 6.3 m and p90 29.6 m. The four
   failures are all street circuits (2018 Australia, Monaco 2018 and 2019,
   Azerbaijan 2019), where the pit lane runs alongside the track and the
   leave-the-racing-line signal is weak. Coverage is 0.928 at permanent circuits
   against 0.825 at street circuits, so **the P3 sample is biased toward permanent
   circuits** and that must be stated wherever P3 is reported.
3. **Motivating race reconstructed** — met. The 2026 Spanish GP appears in the
   calendar as the **Barcelona Grand Prix**, round 7; a name search for "Spanish"
   finds nothing.

### Outcome freeze

Lifted for P1, P2, P3 and P4 as specified in D-28 as amended, with P3 read as
estimation and G3b deleted.

---

## D-36 — The +0.95 prior is an artefact of measuring position before the incident
**Date** 2026-09-15 · **Status** active · **Invalidates** the premise stated in v2 plan §0.3
**Found by** attempting to reproduce D-27 with the A1 pipeline before reading P1

Reproducing the disclosed prior on its own universe (dry mid-race safety cars,
2018–2024) isolated the discrepancy to one definitional choice, the **"before"
position**:

| specification | effect at the flag |
| --- | --- |
| D-27 as originally run | **+0.947** |
| v2 pipeline, D-27 conventions (lap-end "before", retirees kept) | **+0.810** |
| …but "before" measured at the flag instant | **−0.106** |
| …and retirees dropped as well | −0.559 |

The pipeline reproduces the prior when it adopts the prior's conventions, so this
is not a coding difference. Two conventions each move the estimate, and one moves
it across zero.

**The decisive one is the "before" position.** D-27 took each car's position at
the end of the lap *preceding* the safety-car period. That is before the incident
that caused it. Cars which crash out of the race are therefore still counted
ahead of every surviving car, so every survivor's measured "gain to the flag" is
inflated by the retirements the incident itself produced. Measuring the position
at the moment the flag is published — after the incident, which is also the
moment the pit wall actually decides — removes that inflation and the effect
falls from +0.81 to −0.11.

The second convention is retirement handling: `classified_position` is "R" for
retired cars, 13.4% of rows, and coercing it to numeric silently drops them.
`finish_position` gives them a numeric slot. Dropping them conditions on a
post-treatment variable and is the wrong choice; **`finish_position` is adopted**,
so retirees are retained.

**Consequence.** The effect of committing to pit under a safety car, measured
from the state the decision-maker actually observes, is **approximately zero at
the flag** (−0.11, 95% CI [−0.94, +0.73]) and clearly negative five laps after
the restart. The v2 plan's motivating claim — "Real cars that pitted under SC
finished +0.95 ahead of matched stayers" (§0.3) — does not survive being measured
from the decision point. D-27's disclosure was correct that the analysis was
exploratory and not a finding; this is what it looks like when it is tested.

**What this does not change.** The A1 instrument, the escalation base rates, the
reaction-latency benchmark and the window result (median slack +0.4 s, 49.7% of
declarations arriving after the car had to commit) are untouched: none depends on
the outcome. The question they pose — that the anticipatory decision is the median
case — remains well posed. What changes is the expected answer.

**Action.** `attach_outcomes` uses `finish_position` and the flag-instant
position. All four pre-registered analyses are re-run on that basis and reported
as the primary result, with this table shown so the reader can see which
convention produces which number.

---

## D-37 — CORRECTED: the v3b target was approximately right; the resolutions differ
**Date** 2026-09-16, corrected the same day · **Status** active
**Correction** the first version of this entry compared a lap-resolution simulator against a flag-instant target

> **The correction.** The simulator has no intra-lap state, so its "before"
> position is necessarily the end of the preceding lap. Comparing it against the
> flag-instant target of −0.176 was not like-for-like. Re-deriving the target at
> the simulator's own resolution — lap-end "before", with every other correction
> applied (strategic stops only, retirees retained, parked cars excluded) — gives
> **+0.730 (95% CI −0.244 to +1.703)** at the flag and **−1.934** at restart+5.
>
> v3b was calibrated to +0.95 and −1.78. Against the resolution-matched targets
> those are off by 0.22 and 0.15 positions, not by 1.13. **The v3b calibration
> was approximately right and the table below overstated the error.**
>
> What survives, and is the more interesting statement: the same quantity is
> **+0.73 measured before the incident and −0.18 measured at the flag**. That
> 0.9-position gap is the windfall a lap-resolution measurement credits to
> survivors from cars the incident removed. It is why the decision analysis and
> the simulator calibration need different numbers, and why a lap-indexed
> environment cannot represent this decision — which is the v2 plan's §2.1
> premise, arrived at from the opposite direction.
**Source** D-36; corrected targets on the D-27 universe

The v3b simulator revision (D-12) was calibrated against the real-data pair
(−1.78 at restart+5, **+0.95 at the flag**). The second of those is the artefact
withdrawn in D-27. Corrected targets:

| moment | old target | corrected target | v3b simulator | old error | new error |
| --- | --- | --- | --- | --- | --- |
| restart+5 | −1.78 | **−2.051** | −1.79 | 0.01 | 0.26 |
| at the flag | +0.95 | **−0.176** | −0.89 | 1.84 | 0.71 |

**What changes in manuscript v0.8.**

1. **§3.5c** claimed the immediate moment matched "exactly" (−1.79 against −1.78)
   and that the finish moment "remains under-reproduced" at −0.89 against +0.95,
   described as a structural limitation larger than every effect in the paper.
   Both statements move: the immediate moment is now slightly optimistic
   (−1.79 against −2.05) and the finish gap falls from 1.84 to 0.71 positions.
   The simulator is closer to reality than v0.8 says, for a reason that does it
   no credit — the target was wrong.
2. **§3.7's** safety-car-reflex row (−0.563) was read against a real-world
   benchmark of +0.95, implying the simulator over-penalised the reflex by about
   1.5 positions. Against −0.176 the discrepancy is about 0.4. The
   "simulator-conditional" caveat stands but is much weaker.
3. **§3.10's** sensitivity grid was centred on `sc_pit_discount` 0.3 because that
   pair best matched the old targets. Against the corrected pair the already-measured
   sweep points elsewhere: (discount 0.5, pace gain 0.5) fits restart+5 to 0.04,
   and (0.3, 0.5) fits the flag moment to 0.00. No single point fits both, which
   was also true before, but the best compromise is no longer the adopted one.

**Framing for the §3.5c rewrite.** The rewrite should say what actually happened:
a plan-conditional check caught a discrepancy, and the discrepancy turned out to
lie in the *reference measurement*, not in the simulator. The simulator's flag
error against the corrected target is 0.71 positions rather than the 1.84 v0.8
reports. That is the stronger version of the methodological claim — a conditional
test is worth running because it interrogates both sides of the comparison, and
here it exonerated the side under suspicion.

**Action, revised again after evaluating the sweep.** No re-fit is warranted and
**A2 is unblocked at the adopted parameters**. Against the resolution-matched
targets, the adopted v3b setting reproduces restart+5 to 0.14 positions and no
configuration in the sweep gets within 0.58 of the flag moment (adopted: 1.62).
So the restart moment is already fitted about as well as the grid allows, and the
flag moment is not reachable — which is exactly the structural limitation
manuscript v0.8 §3.5c documented. **That claim stands**, with its target number
corrected from +0.95 to +0.730. The only v0.8 text that changes is the target
value and the size of the gap; the conclusion drawn from it does not. The intra-lap resume listed as new
engine work in plan §6 is what would let the simulator address the flag-instant
quantity at all; until it exists, simulator-based leverage is a lap-resolution
statement and must be labelled as one. The RL results in
v0.8 §3.5–3.14 are unaffected in ordering: D-1's sensitivity sweep already showed
the conditional splits are not robust to these parameters, which is why the
mechanism claim was withdrawn, and the overall equivalence held across the whole
grid including both candidate settings.

---

## D-38 — Pre-registration of two heterogeneity splits, for 2026 races not yet ingested
**Date** 2026-09-16 · **Status** binding · **Logged before** any further 2026 race enters the corpus

The corpus holds 2026 rounds 1–11. Everything already read is exploratory by
construction, including the P3 surface. These two splits are registered now so
that the rest of the 2026 season provides a genuinely untouched test of them.

**Hypothesis.** The neutralisation stop shows no net advantage at the flag; its
cost is front-loaded at the restart and recovers over the laps that follow. It
should therefore be worst where recovery cannot complete — few laps left, or a
neutralisation short enough that the field never fully bunches.

| id | split | rule (outcome-blind) | frozen value |
| --- | --- | --- | --- |
| **E1** | laps remaining at flag publication | median over all ingested strategic-stop rows | **30 laps** |
| **E2** | neutralisation duration | median over the same rows | **218.1 s** |

**Direction, pre-specified.** The estimated effect of a strategic stop at the
flag is more negative in the *few-laps-remaining* arm than the many-laps arm
(E1), and more negative in the *short-duration* arm than the long-duration arm
(E2). Both two-sided at α = 0.05; no family-wise correction across E1 and E2,
which answer separate questions.

**Test set.** 2026 races from round 12 onward only. Rounds 1–11 are already read
and may not be used for E1 or E2. Estimator: AIPW as fixed in D-28 item C, primary
outcome positions gained at the flag with retirees retained, reported alongside
points and the restart+5 and restart+10 outcomes.

**Power is expected to be poor** and is stated now rather than discovered later:
a partial remaining season will contribute on the order of ten neutralisations.
E1 and E2 are therefore reported as estimates with intervals, and a null result
is recorded as uninformative rather than as evidence of absence, exactly as P2's
half-effect caveat requires.

**Everything else is exploratory.** Any heterogeneity computed on rounds 1–11 or
on 2018–2025 is labelled exploratory in the paper, including the P3 time-to-commit
surface, whose power branch (D-28 G1 addendum) already made it estimation rather
than test.

---

## D-39 — The escalation model sits on the kill threshold, and the threshold is under-specified
**Date** 2026-09-16 · **Status** open · **Source** D-28 escalation kill criterion

D-28 drops the anticipatory case if escalation is unpredictable from
first-yellow features, at AUC < 0.65. Measured over 838 yellows with a 0.319
escalation base rate, five-fold cross-validation grouped by race, intervals from
a race-clustered bootstrap:

| model | AUC | 95% CI | P(AUC > 0.65) |
| --- | --- | --- | --- |
| logistic | 0.622 | [0.562, 0.674] | 0.14 |
| gradient boosting | 0.666 | [0.618, 0.717] | 0.74 |

**Both intervals straddle the threshold, and the verdict flips with the model
class.** D-28 fixed the number but not the class, which is a gap in the
pre-registration. It is resolved here by *not* choosing the model that passes:
the honest reading is that escalation carries a weak but real signal, at roughly
the level the criterion was meant to exclude.

**Consequence.** The anticipatory case is retained conditionally, with the
weakness carried forward rather than resolved by selection. In practice it is
close to self-correcting: an advisor whose escalation input has an AUC near 0.65
will rarely find an interval clear of zero, so §4.3's abstention rule keeps it
quiet, and the intervention rate reported under plan §5 is the number that will
show whether the anticipatory branch has any content.

**If a future pre-registration sets an AUC threshold, it must name the model
class and the validation scheme**, or the criterion is not decidable.

---

## D-40 — strategic leverage is moderately concentrated, not sharply
**Date** 2026-09-16 · **Status** amended by D-41, corrected by D-42 · **Source** A2 leverage measurement
**Decides** H-L1, and constrains H-L3

G2 required 80% of a race's total leverage to sit in 10% of its decision points.
Measured over 22,948 decision points in 21 races of 2024, with every legal action
evaluated over shared common-random-number futures and rivals static:

| share of decision points | share of total leverage |
| --- | --- |
| top 1% | 8.5% |
| top 5% | 28.2% |
| **top 10%** | **42.7%** |
| top 20% | 61.5% |
| top 36% | 80.0% |

Reaching 80% takes 36% of decision points, not the 10% G2 named. **G2's
threshold was set without grounds and is superseded by the measurement (D-41);
this is not to be reported as a failed gate.** The finding is the enrichment
below: the top decile carries 4.3 times its uniform share.

**It is not a noise artefact, which was the obvious alternative.** Leverage is a
maximum minus a minimum, so estimation noise adds spurious spread everywhere and
biases the measurement *toward* this verdict. Quadrupling the futures from 16 to
64 halves the noise standard deviation; a pure-noise quantity would fall by about
half. Measured mean leverage fell 10.6%, so noise accounts for roughly a fifth of
the spread and the rest is real. The Lorenz curve barely moves (top decile 42.7%
against 45.3%), the two precisions agree on which points matter (Spearman 0.911,
top-decile overlap 0.827), and extrapolating to infinite futures puts true mean
leverage at 0.528 against 0.670 measured.

**What is true instead.** Leverage is *moderately* concentrated: the top decile
carries 4.3 times its uniform share. That is a real efficiency and it is the
honest version of the claim. It is not the 8-fold concentration H-L3's compute
argument assumed, so a hybrid intervening on 10% of points should be expected to
recover something near 45% of the available gain, not the ≥70% H-L3 specifies.

**Two findings that point the same way as the rest of the study.**

1. Leverage is *higher early* in a race (mean 0.837) than late (0.477). There is
   no single decisive moment; if anything the early laps carry more optionality.
2. **The teams are already close to optimal.** The median team gap is exactly
   zero, they took the best available action at 63–67% of decision points, and
   were more than one position from best at only 2.0%. There is very little for
   an advisor to correct, which is the same conclusion the pit-timing work
   reached in v0.8 and the neutralisation work reached in A3.

**Caveat of record.** This is a lap-resolution measurement (D-37). The simulator
has no intra-lap state, so it cannot see the within-lap decision the v2 plan is
built around. Leverage concentrated in the seconds around a flag would be
invisible here. That is a limit on the instrument, not evidence either way, and
it is the strongest remaining argument for the §6 intra-lap resume.

---

## D-41 — G2's threshold is superseded; and leverage points away from opportunity
**Date** 2026-09-16 · **Status** active · **Source** A2 frontier sweep, 2024
**Amends** D-40 · **Decides** H-L3 · **Supersedes** G2 · **Corrected by D-42**

> **Every count and rate in this entry is superseded by D-42**, which drops 1,593
> post-retirement rows from the universe. The direction, the mechanism and the
> conclusions are unchanged; the numbers are not. Read D-42 for the figures of
> record.

### The G2 amendment, as directed by the author

G2's "80% of leverage in 10% of points" was set without grounds, and the
measurement supersedes it. The finding of record is:

> **Top-decile leverage enrichment 4.3×** — below the level H-L3's compute
> argument assumed, above uniform.

This is **not** a failed gate and is not to be reported as one. D-40's "G2 FAILS"
heading is withdrawn; its table and its noise analysis stand.

Mean leverage is reported both ways per the author's instruction: **0.670
positions measured at 16 futures, 0.528 extrapolated to infinite futures.** The
frontier and every derived quantity below use the measured values, so they
inherit the same upward noise bias, which flatters concentration rather than the
conclusion drawn from it.

### The frontier, and why the obvious tail metric is void

Ranking all 22,948 decision points by leverage and intervening on the top
fraction, against the 2,775 positions of gain that were actually available to
recover:

| intervention rate | gain recovered | uniform | vs uniform |
| --- | --- | --- | --- |
| 1% | 1.8% | 1.0% | 1.83× |
| 5% | 6.9% | 5.0% | 1.38× |
| 10% | 17.3% | 10.1% | 1.73× |
| 20% | 37.5% | 20.0% | 1.87× |
| 50% | 80.4% | 50.0% | 1.61× |

**H-L3's target is missed by a factor of four.** It asked for ≥70% of available
gain at ≤10% of points; leverage selection returns 17.3%.

**A tail metric computed the obvious way is meaningless here, and the first
version of this analysis was wrong because of it.** Team gap is `Q(team) − min Q`
and leverage is `max Q − min Q`, so `gap ≤ leverage` for every point, with zero
violations in 22,948. The top-decile leverage cutoff is 1.625 positions, so
*every* point where the team was more than 2 positions from best is necessarily
inside the top decile. "Leverage selection catches 100% of the >2-position
losses at 10% intervention" is arithmetic, not a result, and must not be
reported. The same holds for the 20% rate, whose cutoff is exactly 1.000.

### The finding: teams err least where the stakes are highest

The constraint above guarantees enrichment ≥1 for structural reasons, so the
honest null keeps the constraint and destroys only the information: hold the pool
of ratios `gap/leverage` fixed and redeal it across points independently of
leverage. Against that null, over 200 draws:

| rate | observed | constraint-only null | ratio | null 5–95% |
| --- | --- | --- | --- | --- |
| 1% | 0.018 | 0.084 | 0.22 | 0.070–0.098 |
| 5% | 0.069 | 0.280 | 0.25 | 0.265–0.296 |
| 10% | 0.173 | 0.426 | 0.41 | 0.409–0.440 |
| 20% | 0.375 | 0.614 | 0.61 | 0.601–0.626 |
| 50% | 0.804 | 0.904 | 0.89 | 0.900–0.908 |

Observed recovery sits **far below** the constraint-only null at every rate and
outside its 5–95% band everywhere. Leverage is not a weak signal for where the
team lost value; **it is an actively misleading one.** Relative to what the
definitional constraint alone implies, high-leverage points hold *less* lost gain
than chance.

The mechanism is direct. The probability the team was not on the best action:

| leverage decile | 1 (lowest) | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 (highest) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P(off best) | 0.113 | 0.455 | 0.485 | 0.487 | 0.464 | 0.442 | 0.384 | 0.333 | 0.157 |

The bottom decile is definitional — leverage near zero forces gap near zero — so
the signal is the monotone decline from 0.485 at decile 3 to 0.157 at decile 9.
**Teams are three times less likely to be off the best action when the stakes are
high than when they are middling.** Attention is going where it should.

A compensating effect is real but does not reverse this: when a team *does* err
at high leverage the error is large, mean 1.297 positions against 0.318
elsewhere. That is why the frontier still beats uniform (1.7×) while losing badly
to the constraint-only null (0.41×). Spearman correlation between leverage and
team gap is 0.170.

### What this decides

**H-L3's architecture is refuted on its own terms, and not by a null result.** The
v2 plan gates the advisor on leverage: spend compute where the decision matters.
Measured against real decisions, that gate aims the advisor at precisely the
moments professional teams already handle best. Any leverage-gated advisor
inherits this: it is a property of where human error sits, not of the gating
implementation.

**The corollary is the useful one.** Recoverable value is concentrated in
*middling-leverage* points, which are numerous, individually cheap, and exactly
the moments an advisor gated on stakes would stay silent through. A selector for
a sentinel must be trained on team-gap, not on leverage. Whether such a selector
exists is H-L2, which this decision does not settle and which is now the live
question rather than a supporting one.

### The ceiling, stated plainly

This is the fourth independent measurement to land in the same place, and it
should be reported as **a quantified ceiling on what decision support can offer
from public data, not as a null**:

| measurement | headroom found |
| --- | --- |
| v0.8 pit-timing policy | 0.43 positions |
| A3 neutralisation effect at the flag | ≈0 |
| A2 team gap, median | 0 (best action 63–67% of the time) |
| A2 team gap, >1 position from best | 2.0% of decision points |

Total recoverable gain across a full season of 2024 is 2,775 positions over
22,948 decision points, a mean of 0.121 positions per decision. The ceiling is
low, it is measured rather than asserted, and it is the honest headline of A2.

### Robustness at 64 futures (added after D-49)

D-49 found that team gap is noise-inflated by 29%, and D-48's green-flag
correlation reversed sign under a precision check. This entry's headline was
re-checked the same way on the 21,355 points measured at both precisions.
P(team off the best action) by leverage decile:

| futures | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 0.000 | 0.337 | 0.456 | 0.503 | 0.477 | 0.457 | 0.455 | 0.380 | 0.333 | 0.155 |
| **64** | 0.214 | 0.567 | 0.554 | 0.510 | 0.492 | 0.452 | 0.400 | 0.339 | 0.277 | 0.127 |

**The finding holds and is understated at 16 futures.** At 64 the decline is
monotone from decile 2 onward and roughly twice as steep: the fall across the
range D-41 quotes is 0.277 rather than 0.124. The frontier is likewise stable,
recovering 0.171 of lost gain at a 10% rate against 0.163 measured at 16.

So the mechanism D-41 reports — teams err least where leverage is highest —
survives the correction that withdrew its sibling claim in D-48. What D-49
changes here is the *absolute* ceiling, not this relationship.

**Carried forward.** D-40's lap-resolution caveat (D-37) applies unchanged and is
now the strongest remaining argument for the §6 intra-lap resume: a within-lap
decision structure could place opportunity somewhere this instrument cannot see.

---

## D-42 — A2 universe correction: post-retirement rows were counted as decisions
**Date** 2026-09-16 · **Status** active · **Source** H-L2 feature build
**Corrects** D-40 and D-41 · **Changes no conclusion**

### The error

The A2 leverage measurement stepped the environment to the end of every race,
including laps after the focal car had retired. A retired car's actions all lead
to the identical dead outcome, so those rows carry leverage exactly 0 and team
gap exactly 0. They are not decision points and should never have been in the
universe. **1,593 of 22,948 rows, 6.9%, were post-retirement.**

It surfaced only when decision-time features were added for H-L2: a retired
focal's total time is infinite, so its gap to the car ahead came out infinite,
and 1,593 infinities in a feature column is not a thing one can overlook. Without
that column the rows were indistinguishable from legitimate zero-leverage points.
The corrected universe is **21,355 live decision points**, written to
`artifacts/reports/leverage_2024_live.parquet`.

**Direction of the bias.** Padding the bottom of a Lorenz curve with exact zeros
makes any distribution look more concentrated than it is, so the error flattered
concentration — the same direction as the noise bias already recorded in D-40.
Both point the same way, and the corrected numbers are the conservative ones.

### Corrected figures of record

| quantity | as published | corrected |
| --- | --- | --- |
| decision points | 22,948 | **21,355** |
| mean leverage, 16 futures | 0.670 | **0.720** |
| mean leverage, extrapolated | 0.528 | **0.618** |
| top-decile leverage share | 42.7% | **41.1%** |
| top-decile enrichment | 4.3× | **4.1×** |
| points holding 80% of leverage | 35.9% | **38.5%** |
| team took the best action | 66.9% | **64.5%** |
| more than 1 position from best | 1.97% | **2.11%** |
| total gain available | 2,775 positions | 2,775 positions (unchanged) |
| gain per decision | 0.121 | **0.130** |

Total gain is unchanged because the dropped rows carried none of it.

**The G2 amendment now reads: top-decile enrichment 4.1×**, below the level
H-L3's targets assumed, above uniform. Still not a failed gate.

### Corrected frontier

| intervention rate | gain recovered | vs uniform | constraint-only null | vs null |
| --- | --- | --- | --- | --- |
| 1% | 1.8% | 1.83× | 8.1% | 0.23 |
| 5% | 6.0% | 1.20× | 26.8% | 0.22 |
| 10% | 16.3% | 1.63× | 41.1% | 0.40 |
| 20% | 35.0% | 1.75× | 59.3% | 0.59 |
| 50% | 76.7% | 1.53× | 88.2% | 0.87 |

Observed recovery remains below the null's 5th percentile at every rate.
H-L3's ≥70%-at-≤10% target is missed by a factor of four, as before.

### Corrected mechanism table

Probability the team was not on the best available action, by leverage decile:

| decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P(off best) | 0.230 | 0.476 | 0.493 | 0.473 | 0.465 | 0.442 | 0.378 | 0.330 | 0.147 |

Overall 0.355. The bottom decile stays definitional (leverage near zero forces
gap near zero); the signal is the fall from 0.493 to 0.147 across deciles 3 to 9.
When a team does err at high leverage the error is large, mean 1.346 positions
against 0.320 elsewhere. Spearman correlation between leverage and team gap falls
to 0.104.

**No conclusion in D-40 or D-41 changes.** Leverage is moderately concentrated;
teams err least where the stakes are highest; a leverage-gated advisor aims at
the moments teams already handle well; the ceiling on available gain is low and
measured. Only the numbers move, and they move toward the conservative side.

### Process note

This is the second time in this study that adding a column exposed an error in a
table that had already been written up, after the `stop_kind` filter in A3. Both
were found by building the next thing rather than by re-reading the last one. The
practice worth keeping is that **a derived table is not validated until something
downstream consumes its inputs at a different granularity.**

---

## D-43 — the intra-lap resume is required: 78.5% of the decision is invisible
**Date** 2026-09-16 · **Status** active · **Source** commit geometry × lap boundaries
**Decides** the v2 plan §6 resume question

D-37, D-40 and D-42 all carry the same caveat: every A2 number is lap-resolution,
and a lap-indexed simulator cannot see a decision that lives inside a lap. That
caveat has been stated four times without being measured. It is measured here.

**The test.** A lap-indexed environment can act only at a lap boundary. The commit
point is the last place from which a car can still make the pit entry (A1). So
for each car at each neutralisation, compare the seconds to its commit point
against the seconds to its next lap boundary. If the commit deadline arrives
first, the decision is resolved strictly inside a lap and no lap-indexed
environment can represent it.

Over 3,333 car-events with both quantities:

| | median | IQR |
| --- | --- | --- |
| time to commit | 47.2 s | 24.0–73.4 |
| time to next lap boundary | 66.2 s | 36.6–94.2 |

**The commit deadline arrives before the lap boundary for 78.5% of car-events**
(2,617 of 3,333). By neutralisation kind: 77.4% under safety car, 78.1% under
virtual safety car, 92.2% under red flag.

**The estimate is conservative, and the bias direction is known.** The speed used
for time-to-commit is measured in the seconds immediately before the flag, when
the field is often already slowing for the yellow that preceded it. A depressed
speed inflates time-to-commit, which makes a car *less* likely to be counted as
intra-lap. The true fraction is therefore higher than 78.5%.

### Robustness

The commit margin is a stated parameter, not an estimated one, so the finding is
checked against it and against the known speed bias:

| assumption varied | value | intra-lap share |
| --- | --- | --- |
| commit margin | 0 m (commit = entry, the floor) | 0.761 |
| | 50 m | 0.774 |
| | **100 m (stated)** | **0.785** |
| | 150 m | 0.793 |
| | 200 m | 0.800 |
| pre-flag speed | as measured | 0.785 |
| | ×1.15 | 0.828 |
| | ×1.30 | 0.866 |

**Nothing tested brings it below 0.76.** A margin of zero is the hard floor,
since the commit point cannot lie later than the entry itself, and it still gives
76.1%. Correcting the speed bias in the direction it is known to run moves the
share up, not down. The split by whether a car had already passed its commit
point on the current lap is 90.6% (n=1,698) against 66.0% (n=1,635); both
subgroups are well above half, so the result is not carried by either.

### Coverage, and why its one selection effect does not matter

`time_to_commit` is available for 3,336 of 3,691 event-car rows (90.4%) across 96
of 102 races, with per-season coverage from 74.7% (2026) to 95.8% (2021, 2023).
The uncovered rows are not a random sample: their mean position at the flag is
12.35 against 9.47 for covered rows, so cars further back are more often missing.

That selection is harmless here because **the intra-lap share does not vary with
position**: 0.799, 0.793, 0.768 and 0.774 across position bands 1–5, 6–10, 11–15
and 16–20. Nor does it vary by season, ranging only from 0.753 (2020) to 0.832
(2021) across nine seasons. A quantity that is flat in the variable the
missingness selects on cannot be biased by that missingness.

### What this decides

**The §6 intra-lap resume is not an optional refinement; it is the difference
between measuring the decision and measuring a proxy for it.** Roughly four out
of five neutralisation decisions are resolved in a window the current instrument
cannot represent. Every A2 conclusion — the 4.1× concentration, the frontier, the
finding that teams err least at high leverage — is a statement about the one
decision in five that happens to straddle a lap boundary, plus whatever the
lap-resolution proxy captures of the rest.

This does not retract those conclusions. They are correct statements about what a
lap-indexed environment sees, they were labelled as such from D-37 onward, and
the A3 causal estimates are unaffected because they are measured from real
outcomes on wall-clock time rather than simulated. But it does mean **the ceiling
reported in D-41 is a ceiling on lap-resolution decision support**, and the
question of whether opportunity concentrates in the seconds around a flag remains
genuinely open rather than answered in the negative.

**Order of work.** The resume is now the highest-value remaining item in the plan,
above any further analysis of the lap-resolution leverage surface. H-L2 is
finishing and should be read for what it says about live feasibility, but a
positive H-L2 result on lap-resolution features would not justify building the
gate before the resume exists.

### A test that is NOT run here

The obvious next question is whether the A3 effect of committing to pit differs
between cars whose decision was intra-lap and cars whose decision straddled a lap
boundary. If the intra-lap window carries content, that interaction should show
it, and it would be direct evidence for or against the resume's value.

**It has not been run, and must not be run before it is pre-registered.** D-28
fixed the A3 outcomes and estimators in advance precisely so that a new
subgroup contrast could not be selected after the outcomes were seen, and those
outcomes have now been read. Splitting them on a variable chosen after the fact
is the exact failure mode the pre-registration exists to prevent — and the split
would be especially tempting because D-43 gives a reason to expect an effect.

Recorded here as a candidate for the next pre-registration, with the
specification it would need: treatment and universe as D-28, the moderator being
the intra-lap indicator at the stated 100 m margin, the estimand a difference in
the AIPW effect across the two strata, thresholds and power set before any
outcome column is touched, and the margin sensitivity in the robustness table
above carried through as a pre-committed sensitivity rather than a post-hoc one.

---

## D-44 — H-L2: leverage is predictable, and predicting it buys nothing
**Date** 2026-09-16 · **Status** active · **Source** H-L2, 2018–2023 → 2024
**Decides** H-L2 and the advisor architecture · **Completes** Aim A2

Trained on 110,988 live decision points over 111 races of 2018–2023, validated on
21,355 points over 21 races of 2024 held out entire. Season-held-out rather than
random, because rows within a race share a world and a car and a random split
leaks. Features are decision-time only, nothing requiring a branch: lap fraction,
laps remaining, position, gaps ahead and behind, tyre age and compound, stops
taken, safety-car state, cars alive, legal-action count, car pace mean and spread,
current degradation and pit loss. Post-retirement rows dropped per D-42.

### Leverage is predictable. H-L2 passes on its own terms.

| target | model | R² | Spearman |
| --- | --- | --- | --- |
| leverage | ridge | 0.244 | 0.432 |
| **leverage** | **gradient boosting** | **0.538** | **0.622** |
| team gap | ridge | 0.017 | 0.186 |
| team gap | gradient boosting | 0.084 | 0.339 |

Leverage calibration is near-exact across deciles of prediction:

| predicted | 0.09 | 0.23 | 0.36 | 0.48 | 0.57 | 0.65 | 0.74 | 0.86 | 1.07 | 2.24 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **actual** | 0.12 | 0.23 | 0.36 | 0.46 | 0.57 | 0.64 | 0.71 | 0.82 | 1.05 | 2.24 |

**So the branching is not needed to know where leverage is.** A model on pit-wall
features recovers half the variance of a quantity defined by counterfactual
rollouts, and is well calibrated on an unseen season. That is the live-feasibility
question the plan asked, and the answer is yes.

Team gap is a different matter: R² 0.084, and the calibration fails exactly where
a gate operates, the top decile predicting 0.46 against 0.32 actual.

### What a live gate actually recovers, and why this ends the architecture

A live gate must rank by *predicted* leverage, because true leverage needs the
branching the gate exists to avoid. Share of the gain the team actually lost,
recovered on 2024:

| ranked by | @5% | @10% | @20% |
| --- | --- | --- | --- |
| **predicted leverage — the live gate** | **0.042** | **0.106** | **0.234** |
| uniform (random selection) | 0.050 | 0.100 | 0.200 |
| true leverage — the gate with a perfect predictor | 0.060 | 0.163 | 0.350 |
| predicted team gap — the correctly aimed gate | 0.157 | 0.249 | 0.420 |
| oracle — true team gap | 0.445 | 0.651 | 0.876 |

**The live leverage gate is indistinguishable from choosing at random.** It
recovers 10.6% of lost gain at a 10% intervention rate against 10.0% for uniform,
and at 5% it is *below* uniform. The thin margin a perfect leverage predictor
would have had (16.3% against 10.0%, D-42) is entirely consumed by prediction
error, even though the predictor is a good one by every conventional measure.

This is the sharper form of D-41. There the objection was that leverage aims at
the wrong moments; here the objection is that the version of leverage an advisor
can actually compute aims at nothing at all. **The v2 plan's leverage-gated
architecture is closed, on evidence, at lap resolution.**

### What survives

Aiming at the right quantity does help, and it is the one constructive result. A
gate ranked by predicted team gap recovers 24.9% at 10%, which is 2.4 times the
live leverage gate and 1.5 times what a *perfect* leverage predictor would
manage. That ordering is the design instruction: **train the selector on team
gap, never on leverage.**

But it reaches only 38% of the oracle's 65.1%, on a total of 2,775 positions
across a season, and the oracle itself is the ceiling recorded in D-41. An
advisor built this way would be chasing a fraction of an already small quantity.

### Aim A2 is complete

Four questions were asked and all four are answered. Is leverage concentrated —
moderately, 4.1× in the top decile (D-40, D-42). Does it mark where value is lost
— no, teams err least where stakes are highest (D-41). Is it predictable without
branching — yes, R² 0.538 (here). Does predicting it help — no, the live gate
matches random (here).

**The remaining uncertainty is resolution, not method.** D-43 measured that 78.5%
of neutralisation decisions resolve inside a lap, where none of this can see. Every
statement above is a statement about lap resolution and is labelled so. The §6
intra-lap resume is the only route to changing any of it, and it is now the sole
remaining item of the plan worth building.

---

## D-45 — the intra-lap blind spot was manufacturing leverage, not hiding it
**Date** 2026-09-16 · **Status** active, scope narrowed by D-46 · **Source** intra-lap resume, 2018–2024
**Answers** D-43 · **Tightens** D-41 and D-44 · **Delivers** part of v2 plan §6

> **Scope correction (D-46).** These decisions were frozen at real flag instants,
> but the simulator's own safety car was running at only **2.9%** of them, so
> both arms describe a *green* lap that coincided with a neutralisation. The
> result below is about field placement and is unaffected. It is **not** a
> measurement of the neutralisation decision, and the −24.2% must not be quoted
> as one. D-46 models the flag and reports that separately.

D-43 measured that 78.5% of neutralisation decisions resolve before the next lap
boundary and concluded that whether opportunity hides in that window was open.
The engine work in the plan's §6 is now done, so it is open no longer. The answer
runs the other way: **measuring the decision where it actually happens shows a
quarter LESS leverage, not more.**

### What was built

Three changes, backward compatible to the bit:

* `RaceState.lap_frac` and `VectorRaceState.lap_frac` — per car, not per
  scenario, since the field is spread round the circuit when a flag flies;
* `RaceInputs.commit_frac` — the pit gate from A1 geometry, shutting the stop to
  a car already past it;
* partial-lap costing in both engines, scaling every distance-proportional term
  and leaving the fixed pit loss alone.

Defaults reproduce the previous engine exactly, which is asserted rather than
assumed, so every result from D-40 to D-44 is unaffected by the change. 11 new
tests, 55 in the parity suite.

### The measurement

Paired by construction. For each car at each real neutralisation the race is
advanced to the lap boundary before the flag and leverage computed from that one
state over the *same* CRN futures, three ways: at lap resolution, with the whole
field placed at one fraction, and with the field spread as it really was.

| | decisions | events | races | seasons |
| --- | --- | --- | --- | --- |
| | 2,283 | 129 | 67 | 7 |

| season | lap resolution | intra-lap | change |
| --- | --- | --- | --- |
| 2018 | 0.578 | 0.455 | −21.3% |
| 2019 | 0.706 | 0.443 | −37.2% |
| 2020 | 0.589 | 0.424 | −28.1% |
| 2021 | 0.909 | 0.682 | −25.0% |
| 2022 | 0.631 | 0.489 | −22.5% |
| 2023 | 0.934 | 0.771 | −17.5% |
| 2024 | 0.882 | 0.662 | −24.9% |

**Pooled: −0.178 positions, a 24.2% reduction.** Clustering on events, −0.181
(se 0.0138, p = 2.4e−25), and **127 of 129 events move the same way**. Safety
car −0.179, virtual safety car −0.180, red flag −0.152. Team gap falls with it,
0.163 to 0.130 (p = 1.2e−08). The best action is unchanged at 86.0% of decisions.

### The control arm is what makes this believable, and it caught a bug

The third arm places every car at the *same* lap fraction. The field is then not
spread at all, so a correct implementation must show nothing. Pooled it gives
**−0.0022, p = 0.456** across 2,283 decisions: a clean null.

It did not start that way. The first implementation scaled the partial lap time
*after* applying the traffic follow constraint, so on the resume lap a blocked
car drove straight through the car ahead and the traffic model silently stopped
binding. Nothing raised an error. Leverage appeared to rise from 0.88 to 1.50
(p < 1e−8) and the write-up would have claimed that intra-lap resolution nearly
doubles the value of the neutralisation call.

**The control arm is what exposed it**: the uniform field, which cannot contain
any intra-lap effect, showed a *larger* rise than the spread field. That is
impossible if the effect is about position, and it pointed straight at the
partial-lap mechanics. A regression test now reproduces the fault, and it was
checked against a deliberately reintroduced bug in both engines rather than
trusted to pass — a uniform-fraction version of the same test passes vacuously,
because scaling every car equally preserves the order whatever the constraint
does.

### What it means

**The lap-resolution instrument was overstating leverage at neutralisations by
about a quarter.** Assuming the whole field decides simultaneously on the line
gives the focal car's choice a distinctiveness it does not have; once cars are
placed where they really were, the advantage washes out. The blind spot D-43
found was not concealing opportunity, it was generating it.

Three consequences.

1. **D-41's ceiling is too generous, not too tight.** The recoverable gain it
   reported, already small, is measured on leverage inflated by roughly 24%.
2. **D-44's conclusion hardens.** A leverage-gated advisor was already
   indistinguishable from random selection; the quantity it gates on is now
   known to be overstated where the plan cared about it most.
3. **The A2 caveat carried since D-37 is discharged.** Every number from D-40 to
   D-44 remains a lap-resolution statement, but the direction and size of that
   error are now measured rather than unknown, and correcting it makes the
   study's conclusions stronger rather than weaker.

### Limitations of record

* **Neutralisation instants only.** These 2,283 decisions are flag moments, which
  is where the plan located the decision, not the 21,355 decision points of D-42.
* **43% of rival car-slots clip.** A car more than one reference lap from the
  focal cannot be placed by a single lap index plus a fraction and is pinned at
  the nearest end. The focal is never clipped, so this costs rival-field
  fidelity, not the measured quantity.
* **Lap time is approximated by the circuit reference** when converting a gap in
  seconds to a position round the lap. Good to a few per cent and it cannot
  reorder the field.
* **Tyre age still advances by a whole lap** for a partial lap. Second order, and
  it applies identically to every arm, so the paired contrast is unaffected.
* **Neutralisation is still a per-lap flag**, not the timed event §6 also asks
  for. That remains unbuilt and is the one piece of §6 still outstanding.

---

## D-47 — G4 is not runnable: its test set was spent on the exploratory fit
**Date** 2026-09-16 · **Status** active · **Source** advisor_v1 provenance audit
**Decides** the plan's final gate · **Blocks** the product claim

The plan's §9 makes G4 the gate that decides whether the product claim holds:

> On 2025–26 real outcomes: precision of spoken calls > team baseline at that
> decision point, missed-catastrophe rate lower than always-silent, intervention
> rate ≤ 15%.

**That test cannot be run, and no G4 number should be reported.**

### The audit

`artifacts/reports/advisor_v1.json` records its rule and its metrics but no
script survives to say what it was fitted on, only the label "exploratory" and
`n_decision_points = 2875`. Reconstructing the universes shows exactly one match:

| universe | rows |
| --- | --- |
| 2018–2024, dry | 2,234 |
| 2018–2025, dry | 2,494 |
| **all years, dry** | **2,875** |

So the advisor was fitted on every season in the corpus, and **22.3% of the rows
it was fitted on are the seasons G4 names as its test set**: 260 rows from 2025
and 381 from 2026 rounds 1–11.

| season | rows in the fit |
| --- | --- |
| 2025 | 260 |
| 2026 R1–11 | 381 |

### Why this is not recoverable by re-fitting

Re-fitting the rule on 2018–2024 alone would not restore the holdout. The rule's
two thresholds — laps remaining at 30, duration at 218.1 s — were chosen as
medians over all ingested rows, and the choice to build a rule of that shape at
all followed from surfaces computed on the full corpus. The 2025 and 2026 data
has been looked at, and no procedure applied afterwards makes it unseen.

The only genuinely untouched data is **2026 from round 12**, which D-38 already
reserved and which the corpus does not contain: the neutralisation table holds
2026 rounds 1–11 and nothing later. D-38's E1 and E2 are blocked on the same
races for the same reason.

### What is true instead

The exploratory numbers stand as exploratory and are reported that way, never as
G4:

| metric | advisor_v1 | G4 requires |
| --- | --- | --- |
| intervention rate | 0.278 | ≤ 0.15 |
| precision, positions | 0.541 | > team baseline |
| precision, points | 0.633 | > team baseline |
| missed-catastrophe rate | 0.876 | < always-silent |

**The intervention rate already fails G4's own cap in-sample, by a factor of
nearly two.** A rule that speaks at 27.8% of decision points is not the
abstaining advisor the project set out to build, and it fails that criterion on
the data it was fitted to, before any holdout is involved. Taken with D-44, where
a leverage-gated selector was indistinguishable from random, there is no reason
to expect the holdout would rescue it.

### What would make G4 runnable

1. Ingest 2026 from round 12 onward when those races exist.
2. Re-specify the advisor — on the D-44 finding, the selector must be trained on
   team gap rather than leverage — and freeze its rule in `DECISIONS.md` before
   any round-12+ outcome column is read.
3. State the team baseline G4 compares against, which §9 names but never defines.
   "Precision of spoken calls > team baseline at that decision point" has no
   estimator attached and is not decidable as written; it needs the same
   treatment D-28 gave the A3 outcomes.

Until then the honest statement is that the study has a measured ceiling (D-41,
D-42), a refuted gating architecture (D-44), and **no validated advisor**. That is
a complete result for a dataset-and-measurement paper and an incomplete one for a
product claim, which is the venue decision §9 defers to this gate.

---

## D-48 — leverage lives under the flag; the lost value does not
**Date** 2026-09-16 · **Status** active · **Source** 132,343 decision points, 2018–2024
**Explains** D-41 · **Refines** D-44 · **Closes** H-L1's second clause

H-L1 had two clauses. D-40 tested the first, that leverage concentrates, and
never tested the second: that the concentrated points are *"dominated by
neutralisation windows and pit-window edges"*. The leverage table has carried the
simulator's safety-car state all along, so the second clause is testable without
new computation. Pooling all seven measured seasons, post-retirement rows dropped
per D-42:

| | decision points | mean leverage | median |
| --- | --- | --- | --- |
| green | 123,496 | 0.584 | 0.375 |
| **under a safety car** | **8,847** | **2.625** | **2.312** |

**Leverage under a flag is 4.5 times green leverage.** Safety-car points are 6.7%
of all decisions and **40.4% of the top leverage decile, a 6.0× enrichment.** The
second clause is substantially right — high leverage really does live under the
flag — though 40.4% is concentration, not domination, so it is confirmed in
direction and overstated in degree.

### This explains D-41 rather than contradicting it

D-41 found that teams err least where leverage is highest and reported it as a
fact about attention. It is a composition effect. Spearman correlation between
leverage and being off the best action:

| | correlation | n |
| --- | --- | --- |
| green | **+0.106** | 123,496 |
| under a safety car | **−0.318** | 8,847 |
| pooled | +0.049 | 132,343 |

**WITHDRAWN — see the robustness section below.** The green-flag correlation of
+0.106 does not survive a precision check: at 64 futures it is −0.105. It was a
noise artefact and no claim about green racing running "the other way" should be
made. What survives is that the relationship is far stronger under the flag,
where teams are close to flawless — the error rate falls monotonically
from 0.357 in the lowest leverage decile to 0.017 in the highest. Overall teams
are off the best action 33.7% of the time green and 14.1% under a flag.

So the honest statement replaces D-41's: **teams err least at high-leverage points
because high-leverage points are mostly safety-car decisions, and safety-car
decisions are the ones teams have rehearsed.** D-41's practical conclusion is
unchanged and now has a mechanism.

### The finding that matters for the advisor

Where the recoverable value actually sits:

| | lost gain | share | share of points |
| --- | --- | --- | --- |
| green | 14,562 positions | 93.0% | 93.3% |
| under a safety car | 1,091 positions | 7.0% | 6.7% |

**Lost gain tracks the number of decisions, not the leverage.** Neutralisations
carry 4.5× the leverage and exactly their population share of the recoverable
value. A leverage gate therefore spends its budget precisely where there is
nothing to recover.

Share of lost gain a leverage gate recovers:

| universe | @5% | @10% | @20% |
| --- | --- | --- | --- |
| all points | 0.094 | 0.188 | 0.371 |
| **green only** | **0.131** | **0.229** | **0.410** |
| under a safety car only | 0.026 | 0.060 | 0.149 |

Under a flag the gate is **worse than choosing at random** (0.060 against 0.10 at
a 10% rate). Excluding neutralisation windows lifts it from 0.188 to 0.229.

### What this decides

1. **A leverage-gated advisor must exclude neutralisation windows**, which is the
   exact opposite of the v2 plan's design. The plan gates *on* neutralisations
   because that is where leverage is; leverage is where the decision is hardest
   to get wrong, not where it is most often got wrong.
2. **D-44 stands and is sharpened.** The live gate matched random selection
   pooled; the reason is now visible, since a fifteenth of its budget goes to
   points where it performs worse than random and the rest to a weak signal.
3. **The ceiling is unchanged.** 15,654 positions over 132,343 decisions is
   0.118 per decision, consistent with D-42's 0.130 on 2024 alone.

### The instruction applies to a leverage gate only

Excluding neutralisation windows was tested on D-44's better selector, the one
trained on team gap, and it does nothing there. Trained 2018–2023, validated on
2024, share of lost gain recovered:

| gate | @5% | @10% | @20% |
| --- | --- | --- | --- |
| team gap, all points (D-44) | 0.157 | **0.249** | 0.420 |
| team gap, green only | 0.144 | **0.245** | 0.419 |
| leverage, all points | 0.094 | **0.188** | 0.371 |
| leverage, green only | 0.131 | **0.229** | 0.410 |

So the exclusion lifts a leverage gate by four points and moves a team-gap gate
by nothing, slightly the wrong way. The reason is that the team-gap model already
carries track status as a feature and has learned to discount neutralisations on
its own; it is aimed at the right quantity and does not need to be told where not
to look. **The instruction above is therefore specific to a leverage gate**, and
the more general statement stands: train the selector on team gap, at which point
the exclusion becomes unnecessary rather than merely helpful.

### Robustness at 64 futures, and one claim withdrawn

D-49 showed team gap is noise-inflated by 29% between 16 and 64 futures, so every
claim here was re-checked on the 21,355 points measured at both precisions
(2024 only, hence figures differ from the seven-season headline above).

| claim | 16 futures | 64 futures | verdict |
| --- | --- | --- | --- |
| leverage ratio, flag / green | 4.36× | 4.90× | **holds** |
| P(off best), green | 0.369 | 0.409 | **holds** |
| P(off best), under flag | 0.150 | 0.155 | **holds** |
| lost gain under flag | 0.071 | 0.088 | **holds** (points share 0.064) |
| leverage gate @10%, all points | 0.163 | 0.171 | **holds** |
| leverage gate @10%, green only | 0.195 | 0.192 | **holds, margin shrinks** |
| spearman(leverage, off-best), under flag | −0.316 | −0.360 | **holds** |
| **spearman(leverage, off-best), green** | **+0.084** | **−0.105** | **SIGN FLIPS — withdrawn** |

Everything structural survives. The one casualty is the green-flag correlation,
which reverses sign, and with it the sentence claiming green racing shows more
error at higher leverage. **That claim is withdrawn.** The composition argument
does not depend on it: the pooled decile pattern is still explained by
high-leverage points being disproportionately safety-car points where teams are
near-flawless, and that part is robust at both precisions.

The green-only advantage for a leverage gate also narrows, from +0.032 to +0.021
at a 10% rate. It remains positive at both precisions, so the design instruction
stands, with a smaller expected benefit than the seven-season figure suggests.

**Caveat of record.** Track status here is the *simulator's* stochastic safety
car, not a real neutralisation, and the two differ: D-46's measurement shows the
simulator's own flag is absent at 97% of real flag instants. The contrast is
therefore between simulated flag and simulated green, which is the right
comparison for what a simulator-gated advisor would see, and not a statement
about real neutralisation frequency.

---

## D-49 — team gap is noise-inflated too, and the extrapolation D-42 used is the wrong power
**Date** 2026-09-16 · **Status** active, check now RUN (see final section) · **Source** 16-, 32- and 64-future comparison
**Corrects** D-42's extrapolation · **Lowers** the ceiling again

D-40 established that measured *leverage* is inflated by rollout noise, because a
maximum minus a minimum over noisy estimates is biased upward. The same argument
applies to *team gap*, which is `Q(team) − min_a Q` and carries the same biased
minimum, but it was never quantified. On the 21,355 live 2024 decision points,
measured at 16 and at 64 futures:

| | 16 futures | 64 futures |
| --- | --- | --- |
| mean leverage | 0.720 | 0.644 |
| **mean team gap** | **0.130** | **0.092** |

**Team gap falls 29% when the noise is quartered**, a larger proportional
inflation than leverage's 11%. Spearman between the two measurements is only
0.645, so the ranking itself is substantially noisy.

### The oracle is about a sixth noise

The oracle used throughout D-44 and D-48 ranks points by their *measured* team
gap and scores them on the same measurement, so it is partly ranking noise it
could not have known in advance. Ranking on one precision and scoring on the
independent other:

| intervention rate | oracle scored on itself | ranked on an independent draw | noise share |
| --- | --- | --- | --- |
| 5% | 0.492 | 0.412 | 16.4% |
| 10% | 0.684 | 0.563 | 17.7% |
| 20% | 0.886 | 0.740 | 16.4% |

**The achievable ceiling at a 10% intervention rate is 0.563, not the 0.651
reported in D-44.** The best selector reaches 0.249, so it attains 44% of what is
attainable rather than 38% of an inflated target. The gate is better than D-44
said; the prize is smaller.

### The extrapolation error

D-40 states the mechanism correctly — "quadrupling the futures from 16 to 64
halves the noise standard deviation" — and the bias in a minimum-of-k-noisy-
estimates is proportional to that standard deviation, so the bias scales as
n^(−1/2) and the infinite-future value is `2·m64 − m16`. **D-42 instead
extrapolated with `m64 − (m16 − m64)/3`, which is the Richardson form for a bias
scaling as n^(−1), and is inconsistent with the reasoning D-40 gives.**

| quantity | 16 futures | 64 futures | n^(−1) (as published) | n^(−1/2) (as reasoned) |
| --- | --- | --- | --- | --- |
| leverage | 0.720 | 0.644 | 0.618 | **0.568** |
| team gap | 0.130 | 0.092 | 0.080 | **0.054** |

Under the scaling D-40's own argument implies, true mean leverage is 0.568 rather
than the 0.618 of record, and **true mean team gap is 0.054, not the 0.130 that
every ceiling figure in D-41, D-42 and D-48 is built on.** That is a further 58%
reduction in the recoverable value.

### The check that settles it, and is not yet run

Two precisions cannot identify the exponent; they can only be read under an
assumed one. **A third precision does.** Measuring 2024 at 32 futures and fitting
`m(n) = t + c·n^(−p)` across 16, 32 and 64 determines p from the data instead of
from an argument about which statistic is biased.

**This has now been run — see the section below.** The measured exponent is 0.70
and the true team gap is 0.069, so the correction is a 47% reduction. The
paragraph above is retained because it states the reasoning that turned out to be
wrong: the n^(−1/2) argument was principled and did not survive measurement.

### The check, run: the exponent is 0.70, and neither assumed value was right

2024 was re-measured at 32 futures and `m(n) = t + c·n^(−p)` fitted across all
three precisions on the 21,355 points common to them. Uncertainty is bootstrapped
over decision points, 400 resamples, since three points against three parameters
is exactly determined and has no residual of its own.

| quantity | 16f | 32f | 64f | fitted p | 95% CI | **true value** | 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| leverage | 0.7200 | 0.6726 | 0.6438 | **0.716** | 0.566–0.863 | **0.599** | 0.580–0.617 |
| team gap | 0.1299 | 0.1065 | 0.0921 | **0.699** | 0.526–0.883 | **0.069** | 0.057–0.077 |

**Both quantities give p ≈ 0.70 independently**, and the interval excludes neither
0.5 nor 1.0 outright but sits between them, closer to neither than to 0.7. So the
argument in this entry — that the bias must scale as n^(−1/2) because it is
proportional to a standard deviation — is **not supported**: the measured exponent
is steeper than that. D-42's published n^(−1) form is also wrong, in the other
direction, but happens to land closer.

**Figures of record, replacing every earlier extrapolation:**

| quantity | published (D-42) | n^(−1/2) claim above | **measured** |
| --- | --- | --- | --- |
| mean leverage | 0.618 | 0.568 | **0.599** |
| mean team gap | (0.130, unextrapolated) | 0.054 | **0.069** |

The ceiling correction is therefore real but smaller than this entry first
claimed: **true mean team gap is 0.069, not 0.130 and not 0.054** — a 47%
reduction in recoverable value rather than 58%.

### What does not change

Every *contrast* in the study is unaffected, because both arms carry the same
noise: D-45's paired resolution comparison, D-46's flag decomposition, D-48's
within-status splits, and D-44's gate-versus-random comparison are all
differences of equally noisy quantities. What moves is the absolute ceiling, and
it moves down.

---

## D-46 — the timed neutralisation: what each modelling choice is worth
**Date** 2026-09-17 · **Status** active, headline qualified by §Validation below
**Source** full §6 instrument, 2018–2024
**Completes** v2 plan §6 · **Narrows** D-45 · **Supports** D-48

> **Read the validation section before quoting the +0.785.** Against real
> finishing orders, modelling the flag makes prediction *significantly worse*
> (p = 0.021). The leverage rise is substantially a property of the model's own
> structure, not an established fact about racing.

§6 asked for three pieces of engine work. All three now exist: the intra-lap
resume and commit mask (D-45), and neutralisation as a timed event rather than a
per-lap flag (here). Defaults reproduce the previous engine exactly; 63 tests in
the parity suite.

### Why D-45 had to be redone

D-45 froze the race at real flag instants but **the simulator's own safety car
was running at only 2.9% of them**, so both of its arms described a green lap
that happened to coincide with a neutralisation. Its −24.2% is a fact about field
placement and is reproduced below unchanged; it is not a fact about the
neutralisation decision, and D-45 now carries that scope marker.

### The design

Six arms over 2,283 car-decisions at 129 neutralisations in 67 races and 7
seasons, all paired from one frozen state over shared CRN futures. The arms form
a 2×2 in field placement × flag model, plus two no-flag baselines:

| | flag as laps | flag as seconds |
| --- | --- | --- |
| field on the line | `lap_flag` | — |
| field placed | `intra_flag` | `timed` |

The lap-based arm converts the real duration through the **safety-car** lap time,
not the green one. Dividing by the green lap handed it about 35% more
neutralisation than the timed arm, and the contrast then measured the extra flag
rather than the granularity. Both arms hold the same total flag time.

| arm | mean leverage |
| --- | --- |
| lap (no flag, on the line) | 0.738 |
| uniform (control, field unspread) | 0.736 |
| intra (placed, no flag) | 0.560 |
| lap_flag | 1.526 |
| intra_flag | 1.203 |
| **timed (the full instrument)** | **1.328** |

### What each choice is worth, event-clustered over 129 events

| contrast | effect | se | p |
| --- | --- | --- | --- |
| **modelling the flag at all** | **+0.785** | 0.044 | 1.3e−36 |
| placing the field (flag held as laps) | −0.321 | 0.034 | 4.4e−16 |
| flag in seconds (placement held) | +0.120 | 0.033 | 4.0e−04 |
| placing the field (no flag) — D-45 | −0.181 | 0.014 | 2.4e−25 |

**Modelling the flag dominates everything else by a factor of two to six.**
Neutralisation decisions carry 1.33 positions of leverage against 0.738 for the
same moments measured as green laps, and against 0.720 mean over all decision
points (D-42). Team gap moves with it: 0.163 to 0.380.

**The plan's premise was right and A2 missed it.** The v2 plan located the
decision at neutralisations because that is where it believed leverage was. D-40
to D-44 found leverage diffuse, and part of the reason is that the instrument had
no flag out at the instants that matter. This does not overturn those entries —
their populations and comparisons stand — but it establishes that neutralisation
moments carry roughly **1.8× the leverage of the same moments modelled green.**

### The timed flag matters only for short neutralisations

Holding placement fixed, granularity is worth almost nothing for long events and
a great deal for short ones:

| kind | n | median duration | rounded laps | leverage | timed − lap-granular | p |
| --- | --- | --- | --- | --- | --- | --- |
| red flag | 115 | 949.9 s | 8 | 1.305 | +0.011 | 0.72 |
| safety car | 1,120 | 519.8 s | 4 | 1.318 | +0.030 | 0.074 |
| **virtual safety car** | **1,048** | **83.8 s** | **1** | **1.069** | **+0.239** | **5.4e−14** |

A virtual safety car lasts 84 seconds at the median. The lap-based model cannot
represent anything shorter than one safety-car lap, about 121 seconds, so it
inflates every VSC by nearly half and smooths away the tight window that makes
the decision hard. **The timed model exists for the VSC**, which is 46% of these
events, and is nearly irrelevant to the safety car and the red flag.

This was predicted before it was measured, abandoned when an unfair comparison
contradicted it, and recovered when the comparison was fixed. The record of that
is kept deliberately: the failed prediction was the thing that exposed the unfair
comparison.

### The control arm

The `uniform` arm places the whole field at one lap fraction, so it can contain
no intra-lap effect and must show nothing. Pooled it gives **−0.002**. It has
earned its keep twice: it exposed the traffic-constraint bug in D-45, and it
confirms here that the placement effect is placement and not partial-lap
mechanics.

---

## Validation and mechanism (author's items 1–3 and 5)

### Item 2b — does the richer instrument describe reality better? No.

Leverage is the spread of the model's own Q-values, so an instrument with a new
lever shows more spread partly by construction. The test that breaks the
circularity is plan-conditional replay: freeze each real neutralisation, replay
**every driver's actual strategy** to the end under each flag model, and score
the predicted finishing order against the real one. No policy, no search, no
choice of action anywhere. 129 neutralisations, 200 worlds each, 2018–2024.

| arm | mean abs. error in finishing position | Spearman vs real order |
| --- | --- | --- |
| no flag | **3.174** | **0.664** |
| flag as laps | 3.230 | 0.653 |
| placed, flag as laps | 3.234 | 0.652 |
| timed (full instrument) | 3.189 | 0.661 |

| contrast | ΔMAE | p |
| --- | --- | --- |
| **modelling the flag at all** | **+0.056** | **0.021** |
| placing the field | +0.004 | 0.398 |
| timing the flag (placement held) | −0.045 | 0.064 |
| full new instrument vs no flag | +0.015 | 0.385 |

**Modelling the flag roughly doubles measured leverage and makes real-outcome
prediction significantly worse.** The most likely reason is that the simulator's
neutralisation model — a flat 1.35× lap factor, a 0.5 pit discount and hard
bunching — was calibrated against the *stochastic* safety car, and forcing real
durations through it runs it outside its calibration. The effect on MAE is small
in absolute terms, about 2%, but it is consistent and it points the wrong way.

**The improvement from timing the flag lives in the wrong place.** It is
concentrated in flags lasting more than four laps (ΔMAE −0.129, p = 0.020) and
absent in flags under one lap (+0.011, p = 0.82) — the exact opposite of where
the leverage effect sits. The two do not correspond, so the leverage gain from
timing is not validated by outcome fidelity.

**Consequence.** D-46's headline stands as a statement about the instrument and
not about racing: *a simulator that represents the flag assigns much more leverage
to neutralisations.* Whether real neutralisations carry that leverage is not
established here, and the one test that bears on it points slightly against.

### Item 1 — the mechanism is flag LENGTH, not duration overstatement

The proposed mechanism was that lap discretisation cannot represent short
neutralisations, so the effect should track how far the lap model overstates the
duration, and short safety cars should behave like virtual ones.

**The prediction holds; the mechanism does not.** Among flags under two laps,
safety cars show +0.150 (n = 8, p = 0.051) against virtual safety cars' +0.253
(n = 54, p = 0.0004), and the two are not distinguishable (p = 0.275). Long flags
show nothing for either kind (+0.005 and −0.004). A kind dummy is worthless once
flag length is controlled (−0.036, p = 0.74). **So the claim is general and not
VSC-specific.**

But the overstatement is not what drives it. Regressing the per-event effect on
log(overstatement ratio) gives +0.278 pooled (p = 0.0002) yet **−0.412 within
safety cars alone** — the wrong sign — and in a horse race against flag length the
overstatement term dies:

| regressor | coefficient | p |
| --- | --- | --- |
| log flag length, in safety-car laps | **−0.117** | **0.018** |
| log overstatement ratio | +0.083 | 0.444 |

**The effect tracks how long the flag is, not how badly the lap model misstates
it.** The interpretation that fits: when a flag lasts about one lap, whether a car
reaches the pit before it lifts is genuinely in doubt, and a lap-indexed model
makes that all-or-nothing. Under a four-lap safety car nobody is in doubt. The
general statement is **"lap discretisation cannot represent a flag comparable in
length to a lap"**, which is why it bites on virtual safety cars: they are short,
not because they are virtual.

### Item 2a — the recommendation changes, it does not merely widen

| contrast | best action changes |
| --- | --- |
| modelling the flag | 35.7% |
| placing the field | 14.5% |
| timing the flag | 19.0% |
| **old instrument vs new** | **39.9%** |

Team gap normalised by leverage, which is immune to the spread widening, rises
from 0.275 to 0.366, and the share of decisions where the team was off the best
action rises from 34.2% to 44.8%. So the team-gap result is not an artefact of a
wider spread. It is, however, subject to the same validation caveat above.

### Item 3 — the decomposition is not independently attributable

The flag effect adds a constraint (+0.785) and the placement effect removes
spurious freedom (−0.321). They are **not independent**: across 129 events they
correlate −0.31 (Spearman), and the placement effect nearly doubles when a flag
is present (−0.181 without, −0.321 with) while the two versions correlate only
+0.11.

The three contrasts sum to the direct lap→timed difference by construction, but
**they should not be quoted as separable contributions.** Placement matters more
under a flag because a bunched, slow-moving field makes where a car sits round
the lap decide whether it can take the cheap stop at all.

### Item 5 — reconciling high neutralisation leverage with A3's null

In one sentence, for the paper: **leverage is the spread between the best and the
worst action available, while A3 estimates the average effect of one specific
action (pitting) against another (staying out), so a moment can carry large
leverage — the wrong call is expensive — while the pit-versus-stay contrast
averages to nothing, because which action is best varies by car and situation and
the average cancels what the spread preserves.**

### Item 4 — the Lorenz curve on the timed instrument: concentration does not move

The 4.1× decile enrichment of record (D-40, D-42) was measured with only the
simulator's stochastic safety car. Re-measured over the same 21,355 live 2024
decision points with the **real neutralisations injected at their real durations**
(`measure_leverage.py --real-flags`):

| | baseline | real-flag instrument |
| --- | --- | --- |
| mean leverage | 0.720 | 0.799 |
| mean team gap | 0.130 | 0.138 |
| total gain available | 2,775 | 2,952 |
| top-decile share | 0.411 | 0.406 |
| **decile enrichment** | **4.11×** | **4.06×** |
| points holding 80% of leverage | 0.385 | 0.394 |
| frontier, gain recovered @10% | 0.163 | 0.160 |

**Nothing moves.** G2's amended finding stands at 4.1×, and the intervention
frontier is unchanged. The reason is arithmetic: a real flag is out at only
**2.57% of decision points** (549 of 21,355). Those points carry 3.2× the leverage
(2.399 against 0.756) and 3.1× the team gap, but they are far too few to shift a
distribution built on twenty thousand.

This also reproduces D-48 on real rather than simulated flags: neutralisation
points hold 7.5% of the lost gain against 2.6% of the points, so they are
over-represented in value by about three times while carrying three times the
leverage — the two roughly cancel, which is why a leverage gate gains nothing
from them.

**So the timed instrument changes the picture at neutralisations (D-46 headline)
and changes nothing about the season-level concentration, the frontier, or the
advisor conclusions in D-44 and D-48.** Both statements are true because
neutralisations are rare.

*(These are 16-future measurements and carry the noise inflation D-49 quantifies;
the comparison is between two equally inflated quantities, so the contrast is
unaffected.)*

### Limitations carried

All of D-45's limitations still apply — 43% of rival car-slots clip, lap time
approximated by the circuit reference, tyre age advancing a whole lap for a
partial one. Two more are specific to this entry. The modelled flag is imposed on
a simulated race that did not generate it, so the field state at the flag is the
simulator's, not the real one. And a modelled flag overlapping the simulator's
own stochastic safety car is handled by keeping the car at safety-car pace, which
is correct but rare and lightly exercised.

---

# PACE-F1 v3 (plan of 2026-09-16). Decisions from D-50.

## D-50 — v3 adopted, with two corrections to S1 before it starts
**Date** 2026-09-17 · **Status** active · **Source** `PACE_F1_v3_PLAN.md`, archive audit
**Supersedes** the v2 plan · **Amends** v3 §2.1 and §7

The project shifts to `PACE_F1_v3_PLAN.md`: an equilibrium reference (S1), rule
evaluation (S2, cuttable), and a precision-first decision-error detector (S3,
`sentinel`). The product goal is to flag bad calls rarely and accurately, not to
gain positions on average. The v2 A1 instrument carries forward intact, as do the
standing invariants in §5 — including the control arm, which has now earned its
place three times, and the rule that failed reasoning stays in the log.

Two things in the plan are wrong as written and are corrected here **before** any
S1 result is produced.

### Correction 1 — D-49's noise model must NOT be applied to exploitability

§2.1 instructs that S1.1 exploitability be "noise-corrected per D-49". D-49 fitted
its exponent to *per-decision* team gap and leverage. Race-level exploitability is
a different statistic, and the archive already holds four precisions of it for
2024 (L2 'belief', 1,592 episodes paired across budgets):

| futures | 8 | 32 | 128 | 256 |
| --- | --- | --- | --- | --- |
| mean A | **−0.057** | +0.372 | +0.472 | +0.492 |

Fitting `m(n) = t + c·n^(−p)`, bootstrapped over 400 resamples of episodes:

| statistic | exponent p | 95% CI | true value |
| --- | --- | --- | --- |
| per-decision team gap (D-49) | 0.699 | 0.526–0.883 | 0.069 |
| **race-level exploitability** | **1.033** | 0.652–1.700 | **0.506** |

**The exponents differ, and far more importantly the bias runs in opposite
directions.** Team gap is `Q(team) − min_a Q`: a minimum over noisy estimates is
biased low, so team gap is biased *high* and the correction reduces it. Race-level
exploitability is what a search actually achieves when it executes its chosen
plan: a noisy search picks worse plans and scores worse, so exploitability is
biased *low* and the correction increases it. At 8 futures the measured value is
**negative** — the search is worse than the reference plan — so this is not a
small correction at low budget, it is a sign change in the headline quantity.

Applying D-49's exponent to exploitability would correct the right quantity in the
right direction by luck only. **S1.1 uses the exploitability-specific fit above,
and any new budget requires its own precision series rather than reuse of this
one.** Measured exploitability of professional play at 128 futures is 0.472; the
noise-corrected value is 0.506, i.e. **human play is more exploitable than the raw
number says, not less.**

This does not disturb D-49, which is correct for the statistic it was fitted to.
It disturbs the instruction to reuse it.

### Correction 2 — S1.1 does not reuse existing runs

§7 schedules "S1.1 exploitability (reuses existing runs)" for Sep–Oct. The archive
audit says otherwise. Per-episode closed-loop search results exist for **2024
only**:

| season | closed-loop search episodes | note |
| --- | --- | --- |
| 2018–2023 | none | — |
| 2024 | 1,592 at 8/32/128/256 futures, L0–L4 | the whole precision and ladder study |
| 2025 | none | held-out run covers DP and templates only |
| 2026 | none | same |

So the exploitability **trend over 2018–2026, which is G-E1's deliverable and the
convergence hypothesis's only evidence, requires eight new season runs** at a
fixed budget and at L0 (rivals static), which §2.1 correctly names as the right
configuration. 2024 L0 at 128 futures exists (mean A 0.625) and anchors them.

**Budget consistency is not optional here.** The plan already warns that "an
uncorrected trend could be an artefact of compute budget"; the table above shows
why — the same season and configuration moves from −0.057 to +0.492 on budget
alone, which is larger than any plausible decade-long trend in human skill. Every
season in the trend must run at the same number of futures, and the correction
must be applied uniformly.

### What is unblocked now

S1.3, the meta-game fallback, needs no new search runs and is cheap; the plan
says to run it regardless. It starts immediately and in parallel with the season
runs for S1.1.

---

## D-51 — S1.3: the meta-game has an equilibrium, and it is pure DP
**Date** 2026-09-17 · **Status** active · **Source** `scripts/metagame.py`, 2024
**Delivers** v3 §2.2's fallback · **Feeds** G-E2

The plan runs the meta-game regardless of S1.2 because it terminates by
construction. It does, in six sweeps.

**Construction.** Six strategies per car — the team's real plan, the traffic-free
DP optimum, three one-stop templates (early, balanced, late) and a two-stop. The
game is treated as symmetric in the strategy dimension: a car's payoff depends on
what it plays and on the *mixture* the rest of the field plays, not on which
particular rival plays what. Twenty cars and six strategies is 6^20 joint
profiles, so this reduction is what makes the object estimable at all.

**The focal car's strategy is swept, never drawn.** The first implementation drew
every car including the focal from the mixture, so as the mixture concentrated
the alternatives received about ten samples each per sweep and the best-response
estimate was noisiest exactly where it decides convergence. One focal car per
profile now plays all six strategies against the same field on the same CRN
worlds, which fixes the sample counts at 252 per strategy per sweep and pairs the
comparison. The uniform-mixture exploitability barely moved (0.388 → 0.437), so
the fix changed the estimate's quality rather than its verdict.

### Payoffs at the uniform mixture, 2024

| strategy | payoff (positions vs the all-reference baseline) |
| --- | --- |
| **DP optimum** | **+0.420** |
| 2-stop even M-H | +0.120 |
| the team's real plan | −0.096 |
| 1-stop balanced hard | −0.097 |
| 1-stop early hard | −0.117 |
| 1-stop late hard | −0.331 |

**DP dominates the set outright**, and the iteration walks to a pure mixture on it
(0.997) with within-set exploitability +0.004. G-E2's fallback condition is met:
a stable equilibrium of the meta-game exists.

**The team's real plan sits mid-table, statistically level with a generic
balanced one-stop.** That is a finding about the restricted set, not about
strategy in general: these templates are crude and the real plans are adapted to
circumstances the templates ignore.

### What this number is not

Within-set exploitability of +0.004 at a pure mixture is close to trivially true:
once everyone plays DP and DP is its own best response in the set, there is
nothing left to deviate to *within the set*. **It must not be reported as
"equilibrium play is unexploitable."** The quantity that carries meaning is
exploitability of the equilibrium profile against a richer deviation set — the L0
closed-loop search — measured the same way S1.1 measures exploitability of human
play.

That comparison is the point of §2.3 and is now runnable:
`measure_exploitability.py --rival-profile dp` puts the whole field on DP and
best-responds one car against it. **If the equilibrium profile is more exploitable
than real play, the ceiling is a fact about the game rather than about
strategists**, which is the §2.4 hypothesis. If it is less, human play is
genuinely off-equilibrium and there is something for a detector to find.

### Caveat carried

Payoffs are measured against the all-reference baseline, so a car's score moves
both with its own strategy and with the field's. The best-response *identification*
is unaffected, because the six strategies are compared against an identical field
on identical worlds, and exploitability is a difference in which the field term
cancels. The absolute payoff column above should not be read as a standalone
value.

---

## D-52 — every exploitability number so far was measured against sampled rivals, not real ones
**Date** 2026-09-17 · **Status** active · **Source** env configuration audit
**Invalidates** the first S1.1 sweep · **Corrects** v3 §2.1 · **Blocks** G-E1 until rerun

### The finding

v3 §2.1 reframes existing work as follows:

> The closed-loop search at L0 (rivals static, 128 futures) computes a **best
> response to the observed rival profile**. So the headroom already measured is
> an estimate of the **exploitability of professional human play**.

**It does not, and it is not.** Every run in this project uses the config
`grpo_v2_10m_v3b.yaml`, which sets `rivals: reactive`. That maps to
`rival_plans="sampled"` plus a `RivalRule`, and `PitStopEnv.reset()` then does:

```python
drawn = sampled_strategies(self.race, seed=...)
self.episode_rivals = {d: drawn[d] for d in drawn if d != self.focal}
self.episode_rivals[self.focal] = self.rivals[self.focal]
```

Every rival's plan is **redrawn from a distribution each episode** and the passed
profile is discarded; only the focal keeps its real plan. On top of that a
reactive rule lets rivals respond to the focal, so the profile is not even fixed
within an episode.

**How it surfaced.** A `--rival-profile dp` option, added to put the whole field
on the S1.3 equilibrium, returned a mean of +0.5697 — identical to the real-rival
run to sixteen significant figures. Plans that are discarded cannot change an
answer. Direct check on eight cars of one race:

| env `rivals` | A with real rival plans | A with DP rival plans | profile bites? |
| --- | --- | --- | --- |
| `reactive` (every run to date) | +0.750 | +0.750 | **no** |
| `actual` | −0.625 | +0.000 | yes |

The engine itself responds to rival plans correctly — swapping all twenty at
engine level changes finishing positions and stop counts. The substitution was
being thrown away one level up, in the environment.

### What this invalidates

* **The first S1.1 sweep.** 2018 (+0.170), 2019 (+0.323), 2020 (+0.513), 2021 and
  2024 (+0.570) measure best response against a *sampled* rival distribution with
  reactive rivals. They are moved to
  `artifacts/policies/_v3_reactive_superseded/` rather than deleted.
* **The rising trend I was about to report.** It may survive the rerun or it may
  not; either way it was not measuring what it was said to measure.
* **The `--rival-profile dp` comparison** was inert and produced nothing.
* **The archived ladder and d2_search runs**, which share the config. The
  information-ladder conclusions concern what the *planner believes* about
  rivals, which is a separate axis (`rival_knowledge`) and is unaffected; but
  none of those runs is an exploitability measurement either.

### The distinction that was collapsed

Two different things both called "rivals":

| axis | what it controls | setting used |
| --- | --- | --- |
| `rival_knowledge` (planner) | what the **search assumes** rivals will do | `none` = L0, rivals static |
| `rivals` (environment) | what rivals **actually do** | `reactive` = resampled + responsive |

L0 was set correctly on the planner throughout. The environment was never set to
hold the observed profile. Exploitability is defined against a **fixed** profile,
so the reactive rule is wrong for it twice over: the profile is not the observed
one, and it is not fixed.

The reactive setting is not a bug in itself — it was chosen for *policy training*,
where resampled responsive rivals prevent over-fitting one field. It is simply the
wrong environment for measuring exploitability, and nothing in the code or the
plan flagged the difference.

### Correction

`measure_exploitability.py` takes `--rivals`, defaulting to **`actual`**. S1.1 is
rerun under it for all nine seasons. G-E1 is blocked until that completes.

**Size of the correction, now measured at scale.** The eight-car probe above gave
−0.625 and I wrote that the sign might reverse. **It does not.** Over the full
2024 season, 1,592 episodes:

| environment | mean A | se |
| --- | --- | --- |
| `reactive` (superseded) | +0.5697 | 0.0589 |
| **`actual` (correct)** | **+0.4259** | 0.0598 |

The correction is **−0.144, about a quarter**, and exploitability stays clearly
positive. Professional play *is* exploitable by this search against a fixed
observed profile. An eight-car probe of one race was not a basis for the stronger
claim and should not have been reported as a signal; it is kept here because the
log records what was thought at the time.

**Standing invariant added.** Any measurement whose meaning depends on what the
field does must record `rivals` alongside `rival_knowledge`. Both now appear in
the output JSON.

---

## D-53 — G-E1: professional play is exploitable by ~0.33 positions, and that has not changed since 2018
**Date** 2026-09-17 · **Status** active · **Source** S1.1, 9 seasons, 12,308 episodes
**Passes** G-E1 · **Answers** the convergence hypothesis of v3 §2.4

Best response by the L0 closed-loop search at 128 futures, with the field held on
the **observed** profile (`rivals=actual`, per D-52). One budget for every season,
as D-50 requires.

| season | exploitability | se | episodes | share better than reference |
| --- | --- | --- | --- | --- |
| 2018 | +0.207 | 0.052 | 1,336 | 0.231 |
| 2019 | +0.286 | 0.060 | 1,548 | 0.250 |
| 2020 | +0.437 | 0.062 | 1,148 | 0.238 |
| 2021 | +0.319 | 0.064 | 1,368 | 0.259 |
| 2022 | +0.285 | 0.070 | 1,352 | 0.249 |
| 2023 | +0.440 | 0.066 | 1,512 | 0.280 |
| 2024 | +0.426 | 0.060 | 1,592 | 0.295 |
| 2025 | +0.149 | 0.057 | 1,588 | 0.211 |
| 2026 | +0.435 | 0.077 | 864 | 0.242 |

### The level: exploitable, consistently

**Pooled exploitability is +0.331 positions.** Every season is positive and every
season's interval clears zero. A best response beats the team's own plan on about
a quarter of episodes and loses to it on about 14%.

This is the number v3 §2.1 wanted and had never actually been measured: prior runs
all used resampled reactive rivals, which is not a profile and not exploitability
(D-52).

### The trend: none, and convergence is excluded

| | slope | p |
| --- | --- | --- |
| unweighted | +0.010/yr | 0.515 |
| precision-weighted | +0.009/yr | — |

**95% CI on the slope: [−0.019, +0.039].** The interval **excludes a decline of
0.05 positions per year**, which is the rate that would have halved exploitability
across the archive. So the convergence hypothesis — that teams have been closing
on an equilibrium and that this explains the small ceiling — is **not supported**.
Exploitability has been flat for nine seasons.

**Seasons do differ beyond sampling noise** (χ² = 27.3 on 8 df, p = 0.0006). The
variation is real; it is simply not monotone in time. 2025 (+0.149) and 2020,
2023, 2024, 2026 (≈ +0.43) sit at the extremes with no ordering by year.

**The trend is fragile to single seasons and must not be reported as rising.**

| sample | slope | p |
| --- | --- | --- |
| all nine seasons | +0.010 | 0.515 |
| without 2025 | +0.024 | **0.047** |
| without 2026 | +0.003 | 0.866 |
| without both | +0.029 | 0.092 |

Dropping the single lowest season makes the rise conventionally significant, and
dropping the single highest erases it. **No trend claim survives this, in either
direction.** The defensible statement is the null plus the excluded convergence
rate. Earlier in this work a rising trend was flagged twice on partial data; both
flags are withdrawn here.

### Neither confound explains the season-to-season variation

* **Simulator fidelity.** Per-season plan-conditional replay error against real
  finishing order correlates −0.145 with exploitability (p = 0.76).
* **Field density.** Exploitability is counted in positions, so a compressed field
  converts a fixed time advantage into more positions. The field did compress
  (mean adjacent pace gap 0.102% in 2018 to 0.073% in 2025), but the correlation
  with exploitability is +0.292 (p = 0.45) — the wrong sign for the mechanical
  story and not distinguishable from zero.
* Controlling for both, the year coefficient is +0.022 (p = 0.50).

### What this does to §2.4

The plan offers a hypothesis: if the human profile sits near equilibrium, three
earlier nulls become predictions rather than disappointments. **The first half of
that hypothesis now has evidence against it from two directions.** Exploitability
is not declining (here), and the iterated-best-response profile is less
exploitable than real play on held-out worlds (S1.2, in progress). Professional
play appears to sit a small, stable distance off equilibrium rather than at it.

That is a better result for S3 than convergence would have been: a detector needs
decisions that are genuinely improvable, and 0.33 positions per episode of
standing exploitability is where they live.

### Caveats of record

* **This is exploitability *in the simulator*.** It is what a search with this
  world model can extract, not what a real strategist left on the table. D-46's
  validation showed the simulator's neutralisation handling makes real-outcome
  prediction slightly worse, so the model is not neutral.
* **2026 is 11 races and anomalous inputs.** Its pace posteriors are far wider
  than neighbouring seasons (spread 3.53 against 1.68 in 2025). It is a leverage
  point on any fitted slope, which is why the sensitivity table above exists.
* **Per-race spread is large** (within-season sd 0.23–0.64), so season means are
  noisy even at ~1,400 episodes; the pooled level is the well-estimated quantity.

---

## D-54 — G-E2: iterated best response converges, and its fixed point is not clearly better than human play
**Date** 2026-09-17 · **Status** active, superseded in its numbers by D-58 · **Source** S1.2, 2024, three sweep orders
**Passes** G-E2 (with S1.3 as corroboration) · **Qualifies** v3 §2.4

> **The 12/21 convergence figure here was a sweep-budget artefact.** At a cap of
> 12 sweeps every race settles under every order (D-58). The conclusions stand;
> the convergence count does not.

Start from the profile the teams played, best-respond one car with the L0 search,
freeze it, sweep. Field held on the observed profile (D-52); seeds fixed per car
so a plan only changes when the profile does; 64 futures; all 21 races of 2024.

### It converges, identically under all three orders

| order | met the 0.05 criterion | plans changed per race, sweeps 0→5 |
| --- | --- | --- |
| grid | 12/21 | 18.6 → 11.9 → 8.3 → 5.5 → 4.3 → 3.7 |
| reverse | 12/21 | 18.8 → 12.0 → 7.9 → 6.2 → 5.4 → 5.8 |
| random | 12/21 | 18.8 → 11.0 → 7.0 → 5.6 → 4.4 → 3.8 |

**12 of 21 races meet the pre-registered criterion under every order**, and the
discrete plans-changed count falls monotonically in all three. The iteration
settles; it does not cycle and it does not diverge. G-E2's primary condition is
met, and S1.3's meta-game equilibrium (D-51) corroborates it by a second route.

The exploitability criterion itself is noisier than the discrete count — sweep
means wander between −0.06 and +0.45 with standard errors of 0.04–0.15 — so the
plans-changed trace is the better convergence signal and both are reported.

### The fixed point is less exploitable than human play, but not significantly

Measured on **held-out worlds the iteration never saw**, with the human profile
scored on those same worlds so the two are paired. This is the non-circular
number: with seeds fixed, exploitability *at* the fixed point is zero by
construction and means nothing.

| order | equilibrium | human (control) | paired difference | p |
| --- | --- | --- | --- | --- |
| grid | +0.305 | +0.591874 | −0.287 | 0.221 |
| reverse | +0.215 | +0.591874 | −0.377 | 0.062 |
| random | +0.436 | +0.591874 | −0.155 | 0.529 |
| **collapsed per race** | **+0.319** | **+0.592** | **−0.273** | **0.200** |

All three orders agree in sign. Collapsing orders within race (they share races,
so they are not independent samples), the difference is **−0.273, 95% CI [−0.676,
+0.130], p = 0.20**, Wilcoxon p = 0.19, with 12 of 21 races favouring the
equilibrium. **The point estimate removes 46% of human exploitability; the
interval includes zero.**

**This is a direction, not a result.** It should be reported as such and not as
evidence that the equilibrium profile is harder to exploit.

### The control that makes the comparison possible

The human profile does not depend on sweep order, so its held-out exploitability
must be identical across the three runs. It is: **+0.591874 in all three, to six
decimals.**

That check was not decoration. An earlier version keyed held-out seeds to a car's
*position in the sweep*, so reversing the order gave every car a different world;
the control read +0.313 under grid and +0.528 under reverse, and the two orders
appeared to contradict each other (+0.130 against −0.377, p = 0.011). Almost all
of that gap was seed assignment. The check is now an assertion in
`analyse_ibr.py`, which refuses to compare orders if the control has moved.

### Order dependence

The paired difference ranges from −0.155 to −0.377 across orders, a spread of
0.221 — comparable to the effect itself. §2.2 asked for this explicitly, and the
answer is that **the fixed point reached depends on the sweep order**, so no
single equilibrium is identified. That is expected: the game is almost certainly
not uniquely solvable, and §8 anticipated it.

### What this does to §2.4

Taken with D-53, the convergence hypothesis is in poor shape but not refuted.
Exploitability has not declined in nine seasons (D-53), and the best profile
iterated best response can build is at most 46% less exploitable than real play,
with an interval spanning zero (here). **Human play is not at an equilibrium this
method can find, and it is not obviously far from one either.**

For S3 this is workable. The equilibrium reference exists, converges, and is
reproducible under a stated sweep order; §4.1's `L_eq` can be defined against it.
The honest framing in the paper is that "bad decision" means "improvable against
a converged profile reached by a stated procedure", which is stronger than
"unilaterally improvable against frozen rivals" and weaker than "off-equilibrium".

### Caveats of record

* One season (2024). The plan puts S1.2 on 2024 and this follows it; the level
  should not be generalised across seasons given D-53's between-season
  heterogeneity (χ² p = 0.0006).
* 64 futures, against S1.1's 128. Absolute levels are not comparable between the
  two, and D-50's exploitability noise model applies to both.
* The fixed point is a fixed point of a *realisation rule*: a closed-loop search
  has no plan, only what it produced on a given seed.

---

## D-55 — G-E3: the disagreement classification, and what the coverage gap actually costs
**Date** 2026-09-17 · **Status** active · **Source** S1.4, 2024, grid-order equilibrium
**Passes** G-E3 · **Decides** the detector's coverage policy · **Amends** the mid-race filter for S3

393 car-plans differ between the real profile and the converged equilibrium
(D-54, grid order) across all 21 races of 2024. Each is evaluated by running the
car's real plan and its equilibrium plan against the **same** field and the
**same** 120 CRN worlds, so the contrast is the plan alone.

| class | n | share |
| --- | --- | --- |
| within noise | 196 | 0.499 |
| **recoverable error** | **114** | **0.290** |
| unmodelled constraint | 83 | 0.211 |

**The constraint class is bounded and individually checkable**, which is what
G-E3 requires. Every member resolves to a named row of A1 data:

| check | fired | source |
| --- | --- | --- |
| double-stack with teammate (<40 s) | 66 | lap pit-in stamps + `team_id` |
| damage stop (pit-lane > 120 s) | 34 | paired lap pit-in/pit-out |
| retired | 16 | results |
| weather transition | 0 | **structurally vacuous, see below** |
| tyre allocation exhausted | 0 | functional, cannot bind |

### The coverage split, and why the obvious number is the wrong one

| | races | n | constraint rate | recoverable rate | mean loss |
| --- | --- | --- | --- | --- | --- |
| neutralisation-covered | 6 | 111 | 0.333 | 0.306 | +0.375 |
| uncovered | 15 | 282 | 0.163 | 0.284 | +0.142 |
| difference | | | **+0.170** | +0.022 | |

**That +0.170 does not estimate what the missing check would let through, and
must not be reported as if it did.** The checks applied are *identical* in both
groups — none of them reads the neutralisation event table. The gap measures
something real but different: races that have safety cars genuinely contain more
double-stacks and damage stops.

The number that does estimate the missing check is its **marginal** contribution:
in covered races, how many rows does the event table's `stop_kind` flag that the
lap-based checks miss?

| | covered rows |
| --- | --- |
| lap-based constraint fires | 37 (0.333) |
| neutralisation `stop_kind` fires | 2 (0.018) |
| **fires where lap-based misses** | **0 (0.000)** |
| lap-based fires where `stop_kind` misses | 35 |

**Zero.** The lap-based checks strictly dominate the neutralisation check for
constraint adjudication. The coverage gap costs nothing here.

### Detector coverage policy (decided before G-D1, as required)

**Carry a per-flag marker; do not restrict to covered races.** The marker records
which checks were available for each flag. The evidence above says it will be
uninformative *for constraint adjudication* — the missing check adds nothing — but
it is cheap, it is honest, and the neutralisation table supplies more than
`stop_kind` (event timing, escalation, `time_to_commit`), which a detector may use
for other purposes where coverage does matter. Restricting to the 6 covered races
would discard 72% of the disagreements to buy a check worth zero.

### Two checks that fired zero times, for different reasons

* **Weather is structurally vacuous.** `build_pool` admits dry races only, so a
  wet race never reaches the classifier. 2024's wet rounds (9 and 21) are absent
  from the pool entirely. The zero is **not** evidence that weather constrains
  nothing; it is evidence that the pipeline cannot see weather races. Any claim
  about weather constraints is out of scope until wet races enter the pool.
* **Tyre allocation is functional but cannot bind.** Allocations are SOFT 8 /
  MEDIUM 3 / HARD 2, and equilibrium plans demand at most 8 / 3 / 2 of each. The
  check computes correctly and finds nothing to find.

### The equilibrium profile contains degenerate plans

**24 of 398 cars (6.0%), in 10 of 21 races, carry an equilibrium plan with more
than four stops** — up to twelve. No team runs a twelve-stop race; at ~22 s per
stop that is three laps discarded. These are search artefacts, most likely from
repeated stops looking cheap under a discounted safety-car pit loss.

They do **not** contaminate the error class: their mean loss is **−0.426** (the
real plan is better), and **0 of 114 recoverable errors** have such a plan. The
loss criterion rejects them on its own. But they are a real caveat on D-54's fixed
point, which is partly built on plans that are not strategy, and a plausibility
bound on stop count should be added before the profile is used for anything else.

### The mid-race filter should not be inherited by S3

The A1 event table excludes the opening two laps and the final five. That was
right for A3, which needs a stint either side of the decision. For a
decision-error detector it is wrong at one end.

**Opening-lap decisions are scoreable.** Across the 1,113 excluded opening-lap
rows (64 events, 58 races), the fields a detector needs are near-complete:
position 0.982, tyre age 0.918, `stop_due_proxy` 0.875, compound and stops-taken
1.000, against 1.000 / 0.987 / 0.938 mid-race. And the decisions are real: **29.3%
of cars pit during an opening-lap neutralisation**, against 33.7% mid-race.

There is a modelling caveat, but it is not the one the filter addresses:
**features defined on stint progress are degenerate at lap 1.** Median
`stop_due_proxy` is 0.111 there against 0.667 mid-race, and only 7.4% of rows clear
D-28's frozen 0.9362 threshold against 33% mid-race. The rows can be scored; a
feature asking "is a stop due" answers no by construction, and the lap-1 decision
is different in kind — react to a bunched field with a nearly free stop.

**The closing-five exclusion stands.** Pit rate there is 26.2%, and
`stop_due_proxy` reads 1.044 with 77.9% above threshold while three laps remain:
stint logic fires exactly where the decision is not strategic.

**Decision: S3 includes opening-lap decisions with phase-specific features and
keeps the closing-five exclusion.** This adds 58 races of the highest-consequence
calls in the sport. The canonical event table is unchanged — the unfiltered build
lives beside it — so A3 and D-28's pre-registration are untouched.

---

## D-56 — the stop bound: enforced, but the degeneracy is non-convergence, not a pit-cost error
**Date** 2026-09-17 · **Status** active · **Source** v3 Task 2
**Amends** D-54 · **Adds** an invariant to v3 §5

### The bound

**Rule, logged before counting:** maximum pit stops observed in a dry race in the
archive, plus one. **Realised value: 7 + 1 = 8**, from 3,656 driver-races
(`artifacts/reports/stop_bound.json`).

It is enforced as a legality constraint in `PitStopEnv.action_masks`, not as a
post-hoc filter, so the iteration never leaves the valid region and its fixed
point is a fixed point of a constrained operator. Two tests cover it; the binding
one asserts the mask actually fired rather than passing vacuously (65 in the
parity suite).

**The derived maximum is itself contaminated.** Every 7-stop driver-race in the
archive is damage-affected. Restricting to clean dry racing — no pit-lane time
over 120 s — gives a maximum of 6 and a bound of 7. The clean 99th percentile is
**4**, and 99.3% of clean driver-races have four stops or fewer, so a
maximum-plus-one bound is loose under any reading. **8 is left in force** as the
faithful application of the stated rule; moving to 7 would relocate the pile-up,
not remove it.

### It caps the symptom and does not cure it

| | pre-bound | bounded |
| --- | --- | --- |
| max stops in the grid profile | 12 | 8 |
| plans with >4 stops | 24 | **26** |
| plans sitting exactly at the bound | 2 | **7** |

The count did not fall. Seven plans now sit exactly at 8 — the signature of a
constraint that binds rather than a region the search avoids.

### The mechanism is not the one hypothesised

**The simulator prices stops correctly.** Field held on real plans, one car given
evenly spaced plans of 1–8 stops on identical CRN worlds:

| stops | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean finish | 10.23 | **9.77** | 9.89 | 10.02 | 10.26 | 10.71 | 11.16 | 11.65 |

The second stop is worth +0.463 positions; every stop after it is negative
(−0.126, −0.124, −0.247, −0.447, −0.454, −0.492). Across the cars tested the best
count is 1–4 and **none exceeds 4**. The pit trade is not undercharged, so "the
search is exploiting a region where the model is wrong" does not hold.

**A single best response does not produce these plans.** Searching against the
real profile in the two worst races, 20 of 20 cars realised 1 or 2 stops, and
stop count is uncorrelated with safety-car laps in the realised world (−0.011).
The cheap-stop-under-a-flag route is not it either.

**The degeneracy is emergent in the iteration and tracks non-convergence.**

| | corr with degenerate plans |
| --- | --- |
| plans still moving at the final sweep | **+0.629** pre-bound, **+0.490** bounded |
| sweeps run | −0.205 pre-bound, +0.250 bounded |

In the bounded run, races that hit the six-sweep cap hold **20 of 26** degenerate
plans against 6 in converged races. Where the profile keeps churning, cars
best-respond to a moving target and accumulate stops. The joint contamination is
real, as anticipated; its cause is the iteration failing to settle.

### The bound is not load-bearing

Recomputed over all three orders, with the human control identical at
**0.591874** in all six runs:

| headline | pre-bound | bounded | change |
| --- | --- | --- | --- |
| fixed-point exploitability | +0.3189 | +0.3135 | −0.0054 |
| held-out paired difference | −0.2729 | −0.2783 | −0.0054 |

Paired across races, the change in the difference has **p = 0.978**. Per order the
movements are −0.024, +0.001 and +0.007 in exploitability — inconsistent in sign
and consistent with noise. **The influence of the degenerate plans on both
headlines is bounded and small**, which D-54's conclusions therefore survive.

### Circuit diagnostic: diffuse, not localised

Correlation between degenerate-plan count and pit loss is **−0.057** (p = 0.81),
and with hard-tyre degradation **+0.007** (p = 0.98). Affected races average
23.35 s pit loss against 23.90 s for clean ones. This is not a circuit-specific
pit-cost error, so there is no localised bias to correct and no quiet
contamination of results at particular circuits. One detail worth keeping: the
single worst race (8 degenerate plans of 20) has the season's lowest pit loss,
19.97 s, over 72 laps.

### What should actually control this

**Convergence status, not the stop count.** Ten of twenty-one races hit the sweep
cap, and they carry the great majority of the degeneracy. Any equilibrium-derived
quantity should carry whether its race converged, and G-D1 should decide whether
non-converged races are admissible for the detector. That is a larger and more
useful control than a stop cap, and it is available for free.

**Invariant added to v3 §5:** *no plan in any profile exceeds the derived stop
bound; a violation is an error, not a warning.* Enforced in the action mask and
asserted in `tests/simulator_parity/test_intra_lap_resume.py`.

---

## D-57 — the simulator's stop-count optimum is poorly determined, not mispriced
**Date** 2026-09-18 · **Status** active · **Source** stop curve, degradation and pit-loss validation
**Supersedes** D-56's mechanism section · **Bears on** every strategic result in the project

### The finding, stated as a validation

Holding the field on its real plans and giving one car evenly spaced plans of one
to eight stops on identical CRN worlds — 3,248 evaluations over 21 races and 24
drivers of 2024:

| stops | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mean finish | 10.244 | **10.100** | 10.142 | 10.401 | 10.665 | 10.990 | 11.339 | 11.772 |

The second stop is worth +0.145 positions and every stop after it is negative.
**The simulator reproduces the one-to-two-stop race that teams actually run**, and
its median optimum is 2, matching the real median exactly. That is a positive
validation of the instrument and stands independent of the equilibrium machinery.

**Where it differs from reality is the tail:**

| optimum stop count | simulator | teams, 2024 |
| --- | --- | --- |
| 1–2 | 61.6% | 82.7% |
| 3 | 21.2% | 12.8% |
| 4 | 12.1% | 4.3% |
| **above 4** | **5.2%** | **0.2%** |

A 25-fold excess above four stops. This is the instrument finding that the stop
bound was masking, and it is more interesting than the equilibrium numbers it was
blocking.

### Neither obvious explanation survives

**Degradation matches reality.** Lap time fitted on tyre age within each stint,
with the fuel term removed analytically using the simulator's own
`fuel_effect_pct` — 6,444 stints over 160 races. Units are % of the reference lap
per 10 laps of tyre age:

| compound | real median | simulator | sim − real |
| --- | --- | --- | --- |
| HARD | 0.552 | 0.533 | **−0.019** |
| MEDIUM | 0.598 | 0.601 | +0.003 |
| SOFT | 0.581 | 0.611 | +0.030 |

The hard-tyre difference is significant (Wilcoxon p = 1.7e−10) but runs the
*wrong way* for the hypothesis: the simulator degrades slightly less than reality,
which would favour fewer stops, not more.

*(A first attempt fitted tyre age and lap number jointly and produced impossible
values, −37% per 10 laps. Within a stint the two are collinear and neither is
identified. The fuel term has to be removed analytically, not estimated.)*

**Pit loss matches reality.** 3,716 green-flag stops, time lost versus staying out
measured as in-lap plus out-lap minus two normal green laps:

| | median | mean |
| --- | --- | --- |
| real | 23.01 s | 24.02 s |
| simulator | — | 23.67 s |

Sim minus real is +0.35 s at the median and −0.34 s at the mean; the simulator is
cheaper in 70 of 164 races. Neither direction dominates.

### The mechanism: a flat curve, not a wrong price

**Between one and four stops the simulator's finishing position spans only 0.301
positions**, and the two-to-three step is +0.043. Both sides of the trade are
priced correctly, so their net is nearly neutral across the whole plausible range.
An optimum that flat is poorly determined: ordinary per-car variation moves the
argmin anywhere in one to four, and occasionally beyond. That is what produces
the fat tail, and it is why an optimiser pressed against a limit piles up on it —
46 of 398 plans sit exactly at the bound of 4.

For reference, a real green-flag stop costs a median of 3 positions temporarily
(IQR 1–5), so the levels are not absurd; it is the *net* that is too flat.

### Consequences

1. **The bound at 4 is a plausibility constraint, not a harmless filter.** It
   binds on 11.6% of plans against 4.3% of real driver-races using four stops, and
   it shapes the equilibrium. Its adoption rests on the simulator's unconstrained
   optimum not being strategically realistic, and the headline invariance
   demonstrated across three orders (D-56 amendment below), not on the claim that
   it changes nothing.
2. **The direction cuts opposite ways for the ceiling and for the detector, and
   must be stated separately for each.**

   *For the ceiling it is conservative.* A flat curve understates differences
   between plans, so the true headroom is **at least** what is reported. "The
   residual is small" survives; it may be slightly less small. v0.8's pit-timing
   headroom, A3's neutralisation effects and the A2 leverage measurements all
   inherit this and should say so.

   *For the detector it is NOT conservative.* S3 flags decisions whose
   equilibrium loss clears a noise floor. A flat curve compresses those losses
   toward zero, so genuine errors fall below the threshold and go unflagged.
   This is a **recall** problem, not a precision one — the flags produced should
   still be real — and the design is precision-first and does not target recall,
   so it is survivable. But it must be named: **the detector's silence is partly
   an artefact of the instrument, and the 2.0% intervention rate is plausibly an
   underestimate of how often real errors occur.**

3. **Second-order check, to run at G-D1.** If the flattening is not uniform
   across decision types it biases *which* errors are caught, not only how many.
   Out-lap warm-up and rejoin traffic bear specifically on stop *timing*, so a
   flat curve would compress timing losses more than compound losses. Once flags
   exist, compare the category distribution of flags against the category
   distribution of the raw losses: if a category drops out, the instrument is
   selecting, not the detector.

### The mechanism, identified: the model has no bad pit stops

The variance candidate was tested rather than left as future work, since the
paired pit-in/pit-out stamps were already in hand. The engine draws
`loss ~ N(pit_loss_mean_s, pit_loss_sd_s)` floored at 12 s — a symmetric draw.
Real stops are not symmetric. Over 3,736 green-flag stops:

| | mean | sd | skew |
| --- | --- | --- | --- |
| real | 24.27 s | 6.35 | **3.88** |
| simulator | 23.63 s | 5.03 | **0.35** |

The means agree, as D-57 already established. The **shapes do not**:

| | P(loss > 30 s) | > 35 s | > 40 s | > 50 s |
| --- | --- | --- | --- | --- |
| real | 0.093 | 0.046 | **0.029** | **0.012** |
| simulator | 0.098 | 0.018 | 0.005 | ~0 |
| ratio | 1.0× | 2.6× | **6.0×** | effectively infinite |

**The simulator has essentially no bad pit stops.** A botched release, a slow gun
or a queue behind a teammate costs a real car 40 s or more on 2.9% of stops and
50 s or more on 1.2%; the model produces the first at 0.5% and the second never.

This explains the fat stop-count tail directly and without appeal to a flat
curve being mysterious: **every stop carries a small risk of disaster that the
model does not represent, so an N-stop strategy is understated in risk N times
over.** Multi-stop plans look safer than they are, which is exactly why the
optimum drifts up and why an optimiser pressed against a limit piles on it.

**The general form is worth stating in the paper:** a race simulator that models
pit-stop cost as a symmetric draw around a mean understates the risk of
multi-stop strategies, and the error compounds with stop count. That connects
directly to the downside-versus-mean framing running through this project since
D-14 — the mean is right and the tail is where the content is, here as elsewhere.

**Fix, recorded and not attempted:** replace the normal pit-loss draw with a
right-skewed one fitted to the observed distribution (lognormal or a mixture with
a small disaster component). The settling comparison is the one above — the
distribution of real pit-lane deltas against the simulator's, not the means.

---

## D-58 — the sweep cap was binding; every race converges, and the headlines do not move
**Date** 2026-09-18 · **Status** active · **Source** S1.2 at 12 sweeps, bound 4, 2024
**Supersedes** D-54's convergence count · **Closes** the admissibility question for G-D1

### Non-convergence was a budget artefact

At the original cap of 6 sweeps, 25 of 42 race-orders in the cap study hit the
cap, and D-54 reported 12 of 21 races converging. Raising the cap to 12:

| | race-orders converged | still at the cap |
| --- | --- | --- |
| cap 6 | 38/63 | 25/63 |
| **cap 12** | **63/63** | **1/63** |

**Every race settles under every order.** Median sweeps to settle is 4 and the
maximum is 11, so the tail past 6 is real but short. The one race-order that
reached 12 (2024_20 under random in the subset study) settled at 11 in the full
run.

**Consequence for G-D1: there is no admissibility question.** Nothing is left
unconverged, so there is no exclusion to defend, and the concern that
non-convergence might concentrate in chaotic races — leaving the reference
missing where bad decisions are most likely — does not arise.

### The headlines are unchanged

Collapsed across the three orders, with the human control identical at
**0.577212** in all six runs:

| | cap 6 | cap 12 | change | paired p |
| --- | --- | --- | --- | --- |
| fixed-point exploitability | +0.2609 | +0.2602 | −0.0007 | 0.958 |
| held-out paired difference | −0.3163 | −0.3170 | −0.0007 | 0.958 |

The extra sweeps change the convergence bookkeeping and nothing else.

### Order disagreement, recorded per race

`sweeps_to_settle` differs sharply by sweep order. Only **6 of 21 races** have all
three orders agreeing within one sweep, and **6 differ by four or more**:

| race | grid | random | reverse | spread |
| --- | --- | --- | --- | --- |
| 2024_20 | 8 | 11 | 3 | **8** |
| 2024_5 | 7 | 1 | 9 | **8** |
| 2024_22 | 2 | 1 | 7 | 6 |
| 2024_4 | 3 | 7 | 8 | 5 |
| 2024_10 | 8 | 7 | 3 | 5 |
| 2024_24 | 4 | 7 | 3 | 4 |
| 2024_8, 2024_18, 2024_23 | | | | 0 |

**This is stronger evidence of order dependence than the exploitability spread.**
D-54 recorded that the paired difference ranges from −0.155 to −0.377 across
orders; here the *path* to the fixed point differs by up to eight sweeps on the
same race. Both the destination and the route depend on the order, which is
consistent with §8's expectation that the equilibrium is not unique.

**Reported, not resolved.** A race that settles in one sweep under one order and
nine under another is reaching different fixed points, not the same one by
different routes. The equilibrium reference is therefore always
order-conditional, and every equilibrium-derived quantity carries the sweep order
alongside `converged` and `sweeps_to_settle`.

### A defect fixed in passing

`races_converged` was computed as `len(sweeps) < MAX_SWEEPS`, comparing against
the module default of 6 rather than the cap actually in force. At 12 sweeps any
race settling at sweep 7 or later was counted as unconverged: the first cap-12
grid run reported 14/21 when the per-race fields said 21/21. It now reads the
per-race `converged` field.

That is the third stale-constant defect in this work — after the log banner
printing the default cap, and the sweep argument the banner masked. All three had
the same shape: a module default shadowing a command-line value, silently. Any
summary statistic recomputed from a constant rather than read from the records it
summarises is suspect on the same grounds.

---

## D-59 — the iteration has multiple equilibria; they differ in who does what, not in the racing
**Date** 2026-09-18 · **Status** active · **Source** the three stored fixed points, 2024
**Strengthens** D-58 · **Justifies** the detector's order-robustness condition · **Feeds** S2

D-58 showed sweep order changes the *path* to the fixed point by up to eight
sweeps. Comparing the stored profiles plan by plan shows it changes the
destination too, and far more than the exploitability spread suggested.

### The multiplicity is pervasive, not local

Across 398 cars in 21 races, the number of **distinct plans a car ends with**
across the three orders:

| distinct plans | share of cars |
| --- | --- |
| 1 (all orders agree) | **11.1%** |
| 2 | 28.9% |
| 3 (every order differs) | **60.1%** |

In **8 of 21 races the entire field differs**, and in 2024_5 every car has a
different plan under every order. A race that settles in one sweep under one
order and nine under another was not reaching the same point by a longer route:
a path that terminates immediately means the starting profile was already stable
under that order and was not under the others. **These are genuinely distinct
fixed points, and the iteration selects between them by sweep order.**

### But the racing is the same

Simulating each profile over 96 CRN worlds per race:

| profile | overtakes | stops | finish-vs-grid spread |
| --- | --- | --- | --- |
| grid | 19.20 | 1.67 | 6.73 |
| reverse | 21.18 | 1.68 | 6.77 |
| random | 20.63 | 1.65 | 6.76 |

**Between the three equilibria, nothing differs**: ANOVA p = 0.891 on overtakes,
0.982 on stops, 0.955 on spread. Mean stop count agrees to 0.04 of a stop.

So the multiplicity is a **coordination detail**. Sixty per cent of cars do
something different depending on sweep order, and the field-wide racing is
statistically indistinguishable. Who takes which slot changes; how much racing
happens does not.

### Equilibrium play produces less overtaking than real play

The one aggregate that does move is the comparison against the teams' own plans:

| | overtakes per race |
| --- | --- |
| real profile | 24.74 |
| equilibrium (mean of three orders) | 20.86 |
| **difference** | **−3.88 (−15.7%)** |

Paired over 21 races, t-test p = 0.031, Wilcoxon p = 0.026, with 16 of 21 races
showing fewer overtakes under equilibrium. **Everyone playing a local best
response produces measurably less racing than what the teams actually did.**

This is a result for S2, where the whole premise is that different equilibria
produce different racing. It says the baseline comparison S2 needs — equilibrium
against observed play — has a real effect to measure, and it points the direction
a rule-evaluation study would care about. It is one season and a single effect at
p ≈ 0.03, so it is a lead rather than a finding.

### Consequences

1. **The equilibrium reference is order-conditional at the level of individual
   plans**, which is exactly where S3 reads its losses. A car's equilibrium plan
   is 89% likely to depend on sweep order.
2. **The detector's order-robustness condition now has a justification rather
   than a precaution.** Flag only decisions whose loss survives under all three
   orders. Given 60% of plans differ by order, this is a strong filter and its
   cost in recall should be measured at G-D1, not assumed small.
3. **Multiple equilibria located empirically in a real competitive system is a
   contribution in its own right**, and a more interesting one than a unique
   fixed point would have been.

### Standing invariant added to v3 §5

> **A summary statistic is read from the records it summarises, never recomputed
> from a constant.**

Three defects in this work had one shape: a module default shadowing a
command-line value, silently, while producing plausible output — the log banner
printing the default sweep cap, the sweep argument that banner masked, and
`races_converged` comparing against `MAX_SWEEPS` instead of the cap in force
(reporting 14/21 where the per-race fields said 21/21). The failure mode is
silent by construction and has now cost time three times.

---

## D-60 — the equilibrium overtaking deficit does not survive replication or real data
**Date** 2026-09-19 · **Status** active · **Closes** the coordination hypothesis
**Supersedes** D-59's overtaking result as a finding; it remains a simulator observation

D-59 reported that equilibrium play produces 15.7% fewer overtakes than real play
(p = 0.031, 16/21 races) and flagged it as the first non-deflationary result in
the project. Four checks were specified before believing it. Three ran; the
result does not survive them.

### 1. The fewer-stops confound — passed on 2024, FAILED on 2023

| season | equilibrium minus real, stops per car | p |
| --- | --- | --- |
| 2024 | **+0.038** | 0.81 |
| 2023 | **−0.367** | **0.005** |

In 2024 the equilibrium stops slightly *more*, so the overtaking deficit could not
be mechanical. In 2023 it stops materially *fewer*, so any deficit there is
confounded by exactly the mechanism the 2024 check ruled out.

### 2. Replication on a second season — FAILED

| season | races | real | equilibrium | difference | p |
| --- | --- | --- | --- | --- | --- |
| 2024 | 21 | 24.45 | 21.27 | −3.17 (−13.0%) | **0.039** |
| 2023 | 20 | 26.91 | 25.83 | −1.08 (−4.0%) | 0.500 |
| pooled | 41 | | | −2.15 | 0.049 |

The effect is a third the size in 2023 and not distinguishable from zero. The
pooled p = 0.049 is carried entirely by 2024.

### 3. The real-data test — FAILED, and this is the decisive one

Real on-track position changes per race against the dispersion of stop laps
across the field, 182 races, nine seasons, with circuit fixed effects and controls
for neutralisation count, field size and race length:

| | coefficient | p |
| --- | --- | --- |
| stop-lap dispersion | +0.609 | **0.288** |
| neutralisations | +0.049 | 0.030 |

Raw correlation +0.001. Per one standard deviation of dispersion the simulator
implies **−11.8** overtakes per race; the real data fits **+1.80**, not
distinguishable from zero. A 6.5-fold magnitude gap with agreement only in sign.

The overtake proxy is sound: mean 32.3 per race against a real-world 30–50, and
it rises with neutralisation count as it should.

### 4. Traffic-strength sweep — the one check it passes

| setting | difference | p |
| --- | --- | --- |
| baseline | −13.1% | 0.073 |
| easy passing | −14.2% | 0.050 |
| hard passing | −8.7% | 0.279 |
| low dirty air | −12.4% | 0.074 |
| high dirty air | −15.4% | 0.044 |

Direction is stable across every setting, so the effect is not an artefact of one
traffic parameter. It is simply weak everywhere.

### What stands

**Inside the simulator, on one season, equilibrium play produces less overtaking
than observed play, robustly to traffic parameters.** That is the whole claim.

It does not replicate on a second season, the proposed mechanism — equilibrium
plans clustering into the same pit windows — has no counterpart in nine seasons of
real racing, and the 2023 version is confounded by a stop-count difference. **The
coordination hypothesis is not supported and should not appear in the paper as a
finding.**

### Consequences

* The paper's argument cannot rest on "the racing the sport produces depends on
  teams not being at equilibrium." That sentence is not earned.
* S2's premise is unaffected — rule changes should still be evaluated on
  re-optimised rather than frozen play — but it loses the ready-made result that
  would have motivated it.
* **Per-lap overtake accounting is not built.** It would locate an effect that
  neither replicates nor has external support, so the engine change is not
  justified. Recorded as available if the effect is ever revived.

### Process note

The real-data test cost one query against tables already in hand and settled a
question three further simulator experiments would not have. The project's
standing habit — check against reality before believing the instrument — earned
its place again here.

---

## D-61 — S3 go/no-go: flags survive noise and parameters, but mostly measure the simulator, not the teams
**Date** 2026-09-25 · **Status** active · **Source** `scripts/sentinel_gonogo.py`, 2024
**Blocks** G-D1 as specified · **Motivates** a descriptive (predict-the-team) evaluation mode

### Design (select, then confirm)

Candidates: every 2024 car whose real plan differs from its plan in any of the three
stored S1.2 fixed points (397; 83 constraint-explained, dropped). Alternative
selected on 120 worlds against the real field; loss re-measured on **1,024 fresh
worlds** (disjoint seed) so selection bias cannot enter. Flag requires the confirmed
paired lower bound > m = 0.39 (the 1,024-world null, `detector_margin_1024.json`)
**and** a positive loss in all 11 robustness conditions: the three equilibrium fields,
SC hazard ×0.5/×2, SC pit discount 0.35/0.65, overtaking ×0.5/×2, dirty air ×0.5/×2.

### The funnel

| stage | n |
| --- | --- |
| unconstrained candidates | 314 |
| confirmed loss > 0 | 215 |
| lower bound > 0 | 166 |
| lower bound > 0.39 | 72 |
| ... and sign-robust in all 11 | **67** (16.8% of 398 car-races) |

Winner's curse is modest: selection loss +0.314 → confirmed +0.257. Robustness is
nearly total: 100% of the 72 keep their sign under every SC and traffic variant,
94–99% under each equilibrium field. **The flags are not noise and not parameter
fragility.**

### Why they are still not decision errors

**57 of the 67 flags fall in five races where 25–80% of the whole field is flagged**:
Singapore (16/20), Bahrain (14/20), Austria (14/20), Hungary (8/20), China (5/20). The
alternatives share one pattern per race — soft-soft in Austria, medium-medium instead
of hard-hard in Bahrain, a one-stop onto softs at lap ~12 in Singapore. When twenty
professional teams with proprietary tyre data make the same "error", the parsimonious
reading is that the simulator's compound model is wrong at that circuit, not that the
field is. 16 of the 67 alternatives also run a stint past the 99th percentile of
observed stint length for the compound (soft 46, medium 48, hard 59 laps, 2018–2025);
Singapore's 50-lap soft stint is the clearest case.

Parameter robustness did not catch this because the sweep perturbs SC and traffic,
**not tyre degradation**, and the equilibrium fields are computed by the same model,
so they inherit its compound preference.

**9 isolated, plausible flags remain** (2.3% of car-races). At least two look like
unmodelled constraints the checks miss: Abu Dhabi PIA (stop on lap 4, plausibly
lap-1 contact damage with pit-lane time under the 120 s damage threshold) and
late soft stops (Mexico LEC lap 69, Belgium PER lap 42) that match the 2024
fastest-lap bonus point, an objective the simulator does not model. To verify
individually before any claim.

### Consequences

1. **New constraint class: field consensus.** A candidate in a race where a large
   share of the field disagrees with the model in the same direction is attributed
   to the model. The threshold (25% here) must be fixed before G-D1 runs, not tuned.
2. **New check: stint-length plausibility** against the observed envelope.
3. **New unmodelled objectives:** fastest-lap stops (seasons with the bonus point)
   and lap-1 incident stops.
4. **The robustness grid must add tyre degradation** (deg mean ±1 posterior sd per
   compound); SC/traffic alone is not a test of the component that drives the flags.
5. **The deeper point:** the field's collective choice is information about the
   world that the simulator lacks. How well the planner *reproduces what teams
   actually do* on held-out races is therefore a real-data calibration test the
   project has never run, and it should gate the prescriptive and audit claims.
   See `docs/FRAMEWORK_v4.md`.

Reproducibility note: `classify_disagreements.py` seeds its worlds with Python's
salted `hash(event_id)`, so its S1.4 numbers are not bit-reproducible across runs.
`sentinel_gonogo.py` uses `zlib.crc32`.

---

## D-62 — Gate P1: team pit decisions are predictable from real decision-time state, and the planner is not a model of them
**Date** 2026-09-25 · **Status** active · **Source** `scripts/build_decisions.py`, `scripts/predict_team_decisions.py`
**Passes** Gate P1 (`docs/FRAMEWORK_v4.md` §6) · **Opens** the descriptive mode

### The instrument

`src/pace_f1/behaviour/dataset.py` builds one row per (race, car, lap k) from the
**real** lap table — not from the A2 tables, whose positions and gaps come from a
replay among sampled rivals (D-52). State at the end of lap k-1; track status of
lap k (a `strict` variant drops it). Removed: wet laps, red flags, retirement
pits, damage stops (> 120 s, D-55), penalty passes. 2018–2025, the 153 dry races
`build_pool` admits: 165,703 decisions, 4,661 strategic stops (2.8%).

Train 2018–2023, validate 2024, **test 2025 held out, run once, model unchanged
after validation.** The circuit prior uses strictly earlier seasons only.

### Results (2025 test; 2024 validation within ±0.02 on every metric)

| predictor | log-loss | AUC | AP | ECE | stop within ±2 laps | ±5 |
| --- | --- | --- | --- | --- | --- | --- |
| constant | 0.129 | 0.500 | 0.028 | 0.000 | — | — |
| circuit prior | 0.133 | 0.668 | 0.065 | 0.017 | 0.40 | 0.60 |
| tyre hazard | 0.118 | 0.759 | 0.092 | 0.008 | 0.62 | 0.74 |
| **behaviour model** | **0.099** | **0.867** | **0.219** | **0.002** | **0.68** | **0.79** |
| — without rival features | 0.106 | 0.832 | 0.185 | 0.004 | 0.66 | 0.78 |
| — strict timing | 0.110 | 0.813 | 0.146 | 0.006 | 0.61 | 0.74 |

AP is 7.8× the base rate and calibration is near-exact. Rival context (who just
pitted ahead, behind, teammate, field share) carries real signal: AP 0.185 → 0.219.

**The planner's per-lap best action is not a behavioural model.** It recommends a
stop at 31% of decisions against teams' 2.8%; its first recommended lap in a stint
is a median 16 laps before the real stop, within ±2 laps 3% of the time. At the
planner's recall the behaviour model's precision is 0.19 against the planner's
0.04. This is the D-40/D-49 noise argument at the level of a single argmin: with
leverage near zero on most laps, the best of four noisy Q estimates is a pit
roughly at random.

**Compound choice is not yet predicted.** Given a stop, boosting (0.586) is worse
than a majority rule on current compound × stops × two-compound need (0.651).
Needs sets-remaining and circuit features.

### Gate P2 as specified does not pass

Per-race planner agreement with teams does not track D-61's flag share (Spearman
|ρ| ≤ 0.07, p > 0.7). The per-lap planner signal is noise-dominated, so it cannot
locate model error. D-63 finds the mechanism directly instead.

---

## D-63 — the flags, and much of the headroom, come from extrapolating tyre wear past the data
**Date** 2026-09-25 · **Status** active · **Source** D-61 table, 2024 laps
**Explains** D-61 · **Puts at risk** D-53's level and every in-simulator gain

The simulator's degradation posteriors (`deg_ec_c`) are fitted on each race's own
laps (`bayesian_ssm`, session R), linear in tyre age. They are therefore observed
only at the tyre ages teams chose to run. For each D-61 candidate, the excess of
the alternative plan's longest stint over the oldest tyre age of that compound in
that race's pace-valid laps:

| group | n | alternative beyond race support | median excess |
| --- | --- | --- | --- |
| consensus flags (D-61) | 57 | **0.96** | **+20 laps** |
| isolated flags | 10 | 0.50 | 0 |
| unflagged candidates | 247 | 0.47 | 0 |

| unconstrained candidates | n | mean confirmed loss of the real plan |
| --- | --- | --- |
| alternative inside support | 138 | **+0.080** |
| alternative beyond support | 176 | **+0.395** |

Teams avoid long stints for a reason the data cannot show, precisely because they
avoid them: selection censors the high-age region, and a linear fit extrapolated
into it prices a 50-lap soft stint as cheap. The field-consensus pattern of D-61 is
this censoring seen from the outside.

### Consequences

1. **Every planner and audit result must restrict plans to the observed support**
   (per race and compound, or a pooled envelope with a margin), or report the share
   of its gain that comes from beyond it. Implement as a legality constraint in the
   action mask, as D-56 did for the stop bound.
2. **D-53's +0.33 exploitability must be re-measured under that constraint.** The
   stored runs keep no plans, so the share of it that lives beyond support is
   unknown. Inside-support candidates here gain 0.08, which suggests the level
   could fall substantially.
3. The descriptive mode is not a side feature. It is what located the failure: the
   field's choices carry information about tyres that public lap data censors.

---

## D-64 — the tyre-support constraint: exploitability falls 28%, and the detector reaches its operating rate
**Date** 2026-09-25 · **Status** active · **Source** `measure_exploitability.py --tyre-support`, `iterated_best_response.py --tyre-support`, `sentinel_gonogo.py --tyre-support`, `analyse_tyre_support.py`
**Implements** D-63 consequence 1 · **Revises** D-53's level for 2024

### The constraint

`RaceInputs.max_stint` (default None: every planner exactly as before). Set by
`with_tyre_support(race, strategies)`: per compound, the longest stint any car
actually ran in that race, **floored at the pooled median stint** (soft 17, medium
20, hard 27). The floor exists because without it a compound run only for a two-lap
fastest-lap attempt gets a cap of 2 and the planner chains two-lap stints until the
stop bound forces it past the cap (first run: 7.3% of plans still beyond support;
with the floor: 2.5%, all at the stop bound). Every real plan is inside its own
race's support by construction, so the reference still scores zero.

Enforced in two places: the DP tables (a lap may only start from tyre age < cap,
since running it makes the stint age+1 long whether the car then stays or pits;
only the finish may sit on the cap) and the env mask (`tyre_support` hit: staying
out is illegal if it would race `next_lap + 1` past the cap). A unit test caught an
off-by-one in the first version of both. 201 tests pass; the two previously failing
tests were stale (stop_kind label, missing `stop_bound` key) and are fixed.

**Default behaviour unchanged:** the unconstrained 2024 rerun reproduces D-53 on
1,579 of 1,592 episodes; the 13 that differ all used 5–12 stops in the original run,
which predates the 4-stop bound (D-58). Mean unchanged at +0.426.

### Exploitability, 2024, 128 futures, same seeds

| | mean | se |
| --- | --- | --- |
| unconstrained (D-53) | +0.426 | 0.060 |
| **within tyre support** | **+0.306** | 0.058 |
| paired drop | +0.120 | 0.037 |

48.5% of unconstrained best responses ran a stint past support; they contribute 59%
of the unconstrained mean. The drop is concentrated where D-61's consensus flags
were: Austria +0.38 → −0.14, Bahrain +0.80 → +0.21, Singapore +1.32 → +0.71.
**Exploitability remains clearly positive within support.** D-53's other seasons are
not yet re-measured; the pattern suggests roughly a quarter off each.

Constrained S1.2 converges 21/21 in all three orders; on held-out worlds the
converged profiles are exploitable by −0.02 to +0.13 against +0.35 for human play.

### Detector funnel, within support

| stage | unconstrained (D-61) | within support |
| --- | --- | --- |
| candidates (constraint-explained removed) | 314 | 313 |
| confirmed LB > 0.39 and sign-robust in all 11 | 67 | 26 |
| not field consensus (≥25% of the race flagged) | 10 | 14 |
| not fastest-lap stop / consecutive real stops / early green-flag stop / degenerate alternative (stint ≤ 2) | — | 6 |
| no real stop under a real SC/VSC | — | **4 (1.0% of car-races)** |

The last three rules were written after reading the 14 isolated flags, so the
**4 are a development result, not a validated one.** They are the reason G-D1 must
freeze its rule set before it runs.

The SC/VSC rule is structural, not cosmetic: plan-level evaluation scores a stop the
team made *because* of a real safety car in worlds where the simulator's safety car
falls at random. Such plans must be scored on the timed-flag instrument (D-46) or
excluded. China's RUS and SAR (stops on laps 23/24 inside the laps 21–31
neutralisation) are this case.

---

## D-65 — the degradation model inverts compound ordering in 73% of races, and every surviving flag sits in one
**Date** 2026-09-25 · **Status** active · **Source** `deg_ordering_2018_2025.parquet`
**Qualifies** D-64's four flags · **Names** the next modelling fix

The event-compound degradation posteriors (`deg_ec_c`, fitted on the race's own laps)
put soft below medium or medium below hard in **112 of 153 races (73%)**, every
season 43–94%. Singapore 2024: soft 0.15 %/10 laps against medium 0.63 and hard 0.58.

A plausible mechanism, not yet tested: compounds are not placed at random in a race.
Softs are run late on low fuel and a rubbered-in track, with nothing left to save;
hards are run in the heavy-fuel middle. A per-compound slope fitted on that data
absorbs stint placement, so late-race compounds look durable. This is a second
selection effect beside D-63's censoring of stint length.

| 2024 candidates | races | n | mean loss | flag rate | surviving flags |
| --- | --- | --- | --- | --- | --- |
| monotone wear ordering | 5 | 92 | 0.067 | 0.011 | 0 |
| inverted | 14 | 221 | 0.206 | 0.113 | **6 of 6** |

**All four D-64 flags are in inverted races** (China, Singapore ×2, Bahrain), and each
alternative moves onto the compound the inversion flatters. They cannot be presented
as decision errors until the tyre model is fixed. Constrained exploitability does
*not* differ by ordering (+0.303 vs +0.314), so the inversion drives the flags more
than the headroom.

### Consequence

The tyre model is now the binding constraint on both the prescriptive and the audit
mode. Candidate fixes, in order of cost:
1. a monotone prior across compounds (soft ≥ medium ≥ hard in wear) in `bayesian_ssm`;
2. a stint-placement correction (fuel and track evolution by race lap, identified
   across stints that start at different laps);
3. revealed-preference calibration from the behaviour model (FRAMEWORK_v4 §1.1).
The test for any of them: held-out lap-time prediction no worse, and the share of
inverted races falls.

---

## D-66 — pace model v3 (monotone wear): inversions gone at <1% predictive cost; headroom −43%; no audit flag survives the tyre-model change
**Date** 2026-09-25 · **Status** active · **Source** `bayesian_ssm --monotone`, `compare_pace_models.py`, `sentinel_rules.py`, runs tagged `_pacev3`
**Implements** D-65 fix 1 · **Decides** G-D1's robustness set

### The model

`model(..., monotone=True)`: HARD's event wear rate is partially pooled as before;
MEDIUM and SOFT add positive log-normal increments, partially pooled across events,
so SOFT ≥ MEDIUM ≥ HARD at every event by construction. `deg_ec_c` and `mu_deg`
keep their names and shapes, so the simulator reads v3 unchanged. Selected per run
by `PACE_MODEL_VERSION=v3` (default still v2); the pool cache and every output file
carry the version. Fits run on CPU (`JAX_PLATFORMS=cpu`): eight concurrent GPU
fits exhausted device memory on the shared machine. 2019 seed 0 did not converge
(R-hat 3.5e4, as v2's seed 0 had not); seed 1 converged (1.018), the failed fit is
kept as `_bayes_v3_2019_seed0_nonconverged`.

### Predictive cost: small

Same 20% held-out laps per event as v2:

| | v2 | v3 |
| --- | --- | --- |
| events with inverted wear ordering | 0.69 | **0.00** |
| held-out CRPS, mean change | — | **+0.76%** (range +0.15% to +2.7%) |
| held-out MAE, mean change | — | +0.83% |
| 90% coverage | 0.887–0.910 | 0.887–0.906 |

The data barely identifies compound ordering: forcing it costs under 1% of
predictive skill. Singapore 2024 moves from soft 0.15 / medium 0.63 / hard 0.58 to
0.61 / 0.60 / 0.58 — the compounds wore alike, and v2 had turned that into softs
outlasting hards.

### Headroom, 2024, 128 futures

| | unconstrained | within tyre support |
| --- | --- | --- |
| v2 | +0.426 (0.060) | +0.306 (0.058) |
| **v3** | +0.275 (0.054) | **+0.244 (0.055)** |

The two fixes overlap: under v3 only 29% of best responses leave support (v2: 49%)
and the constraint's extra drop is +0.031 (se 0.029). **Combined, 43% of the
in-simulator headroom over teams was tyre-model artefact.** +0.24 remains.

S1.2 under v3 + support converges 21/21 in all orders, and on held-out worlds the
converged profiles are **not** less exploitable than human play (+0.18 to +0.23
against +0.27; p = 0.48–0.75). Under v2 they were (≈0 against +0.35). With a
physically ordered tyre model, the teams' profile is as close to a fixed point as
the model's own equilibrium. This reopens v3 plan §2.4's convergence reading that
D-53 set aside; it is not yet tested on other seasons.

### The audit mode

`scripts/sentinel_rules.py` freezes D-64's post-screen rules. Applied unchanged:

| | robust flags | after rules | flags |
| --- | --- | --- | --- |
| v2 + support | 26 | 4 | Singapore LEC, COL; China SAI; Bahrain ALO |
| v3 + support | 22 | 4 | Imola MAG, HUL; Bahrain STR; Spain BOT |
| **both versions** | 12 | **0** | — |

Confirmed losses correlate 0.86 across versions, and 12 robust flags recur. **Every
recurring flag is removed by a rule** — fastest-lap stops (PER, LEC), an incident
(ALB), an early green-flag stop (PIA), degenerate alternatives (OCO, BOT), and six
Hungary cars caught by field consensus. The version-stable signal is real but is
not strategy error: it is a different objective, an incident, or a field-wide
pattern. Everything that survives the rules changes with the tyre model.

### Decisions

1. **Tyre-model robustness joins the flag conditions**: a flag must survive under
   v2 and v3 (and any later tyre model). This is the condition D-61 found missing.
2. **On 2024, with that condition, the audit mode flags nothing.** Per v3 plan §6's
   kill criterion for G-D1, the honest statement at this point is that plan-level
   decision errors are not separable from tyre-model error on public data. This is
   one season and one planner; it is not yet the formal G-D1, which needs the rule
   set fixed (done) and 2018–2023.
3. v3 becomes the recommended pace model for new work; v2 stays the default only
   so that existing results reproduce.
4. The Hungary 2024 cluster (6–7 cars, both models, hard-hard real plans against a
   later soft/medium stint) is the one pattern worth an individual look: it is
   either a field-wide misjudgement or an error shared by both tyre models.

---

## D-67 — predict + honest evaluation: compound model, evidence cards, whole-race mimicry
**Date** 2026-09-26 · **Status** active · **Source** `predict_compound.py`, `evaluation/evidence.py`, `evidence_card.py`, `behaviour/rollout.py`, `mimic_races.py`
**Adopts** the reframe after D-66: the product is the predict mode plus the honest-evaluation mode

### Compound choice is predictable once the field is in the features

`behaviour/compound.py` adds, per stop: compounds this car has used, what the field
fitted in the previous five laps, the teammate's last fitted compound, and the
circuit's earlier-season choice rates by stops × laps-left.

| accuracy given a stop | majority rule | circuit history | boosting | without field/teammate |
| --- | --- | --- | --- | --- |
| 2024 (validation) | 0.692 | 0.661 | **0.750** | 0.698 |
| 2025 (test) | 0.651 | 0.536 | **0.730** | 0.634 |

The gain is almost entirely what the field and the teammate just did: teams copy.
D-62's failure (boosting below the majority rule) was missing features, not a
missing signal.

### Evidence cards (honest-evaluation mode)

`evaluate_claim(event, driver, alt_stops)` runs every validated check on one claim
and returns an `EvidenceCard` (markdown/JSON), never a bare verdict: noise (1,024
fresh paired worlds vs m = 0.39), parameter sign stability, **tyre model (must clear
m under v2 and v3)**, tyre support, the D-64 rules, and the behaviour model's
probability that a professional team makes the first differing call. Verdicts in
priority order: explained, within noise, model-dependent, beyond data, supported.
About 30 s per claim; CLI `scripts/evidence_card.py`; three tests.

Examples: Singapore 2024 LEC "pit lap 34 for softs" — noise passes (+0.61) but v3
gives +0.23 (LB +0.13): **model-dependent**. Mexico 2024 LEC — **explained**
(fastest-lap stop). Imola 2024 MAG "two-stop, medium lap 25, hard lap 40" —
**supported** (v2 +0.63, v3 +0.58, LB +0.45), with a professional team pitting at
lap 25 in that state with probability 0.06. It is an unconventional call that
survives every check here; it is the kind of case the card exists to surface for a
human look, not a finding. Field consensus and equilibrium fields are not in the
card (they need race-level runs) and the card says so.

### Whole-race mimicry

Every car in a held-out race driven lap by lap by the pit and compound models
(trained on earlier seasons), 16 worlds × 21 races of 2025, compared to the real
plans against two baselines that do not watch the race: plans drawn from the
circuit's history, and each car's DP optimum.

| mean distance to real plans | behaviour | history | optimum |
| --- | --- | --- | --- |
| stop-count TV | **0.392** | 0.443 | 0.425 |
| first-stop lap, W1 (laps) | **6.21** | 6.90 | 8.77 |
| all stop laps, W1 (laps) | **6.17** | 6.55 | 8.85 |
| compound-sequence TV | **0.598** | 0.661 | 0.619 |

Behaviour is closest on every metric on average and closer on timing than the
optimum in 76% of races, but the margins are modest, it stops too little (1.46 per
car against 1.69), and sequences are barely better than the optimum. Per-decision
skill (AUC 0.87) only partly survives compounding over a race: small per-lap errors
and two simulator approximations (no VSC; `sc_now` misses deployments during the
lap) accumulate. This is the honest level of the mimic claim today.

Process note: the first mimic run let each worker's boosting library claim every
core (658 CPU-minutes in 4.5 minutes on a shared machine) and retrained the models
in every worker. Models are now trained once before the fork and workers are held
to one thread.

---

## D-68 — G-D1 on 2018–2024: 27 flags survive both tyre models; 17 hold on a common alternative; 13 go to manual review
**Date** 2026-09-26 · **Status** active, review pending · **Source** `run_gd1.py`, `analyse_gd1.py`, `gd1_cards.parquet`, `evidence/gd1_review.md`
**Revises** D-66 decision 2 (which rested on 2024 alone)

Constrained S1.2 (3 orders) → `sentinel_gonogo.py` → frozen `sentinel_rules.py`, under
pace v2 and v3, every season 2018–2023 (2024 from D-64/D-66). ~3 h wall clock.

| season | car-races | robust v2 | robust v3 | final v2 | final v3 | **final in both** | loss corr v2/v3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2018 | 332 | 22 | 12 | 16 | 7 | 6 | 0.79 |
| 2019 | 387 | 46 | 30 | 12 | 16 | 9 | 0.77 |
| 2020 | 287 | 14 | 7 | 2 | 2 | 1 | 0.86 |
| 2021 | 342 | 28 | 11 | 13 | 3 | 3 | 0.80 |
| 2022 | 337 | 28 | 19 | 6 | 9 | 4 | 0.89 |
| 2023 | 375 | 19 | 16 | 6 | 5 | 4 | 0.93 |
| 2024 | 396 | 26 | 22 | 4 | 4 | 0 | 0.86 |
| **all** | 2,456 | | | | | **27 (1.10%)** | |

**2024 was the exception, not the rule**: D-66's "no flag survives the tyre-model
change" does not hold across seasons.

"Final in both" matches the car, not the alternative: the two runs chose the same
alternative plan for only 7 of 27. So each was re-tested as one claim — the v2
alternative — with an evidence card (both tyre models on the same plan):

| verdict | n |
| --- | --- |
| supported | 17 |
| model-dependent | 5 |
| within noise | 5 |

**Race-control messages explain 4 of the 17** (24%, against 12% of all candidates):
Brazil 2018 OCO (collision, stop-go), Monaco 2018 SIR (drive-throughs), Italy 2019 VET
(spin lap 7, collision with STR, 10 s stop-go lap 12) and STR (drive-through lap 15).
The D-64 rules missed them because the stops were more than two laps apart and after
lap 5. A race-control check (stop-go/drive-through, spin, collision, black-and-orange
flag naming the car) is added to the evidence card. It was written after seeing
these flags, so it is a development rule.

**13 claims remain for manual review** (`artifacts/reports/evidence/gd1_review.md`),
0.53% of car-races. They are the audit mode's output on seven seasons: plan-level
claims that survive noise, parameters, both tyre models, tyre support, objective
and incident rules, and official incident messages. Whether they are errors is
not something the simulator can settle; that is what the review is for. Caveats
before reading them as errors: tyre wear is per event and compound, **shared by all
cars**, so a car-specific tyre problem is invisible (two same-team pairs appear:
Alfa Romeo, Abu Dhabi 2022; and Haas cars recur); the behaviour model gives several
alternatives' first call a probability of 0.01–0.10, so they are unconventional as
well as untested; and Monaco's traffic is the part of the simulator validated least.

### G-D1 status

Operating point: 0.53% of car-races flagged after automatic checks, inside the ≤ 2%
target. Precision is unknown until the review. Per v3 plan §6 the rubric
(defensible / questionable / clear error / insufficient information) was fixed before
the review; matched unflagged controls should be mixed in blind if a second reviewer
is available.

---
---

# PACE-F1 v5 — in-race decision review

Decisions from D-69 accompany `PACE_F1_v5_PLAN.md` (prepared 2026-10-11), which
supersedes `PACE_F1_v3_PLAN.md` and `docs/FRAMEWORK_v4.md`.

---

## D-69 — scope narrows to in-race decision review; the system comes first, the paper second
**Date** 2026-10-11 · **Status** active · **Source** author decision, `PACE_F1_v5_PLAN.md`
**Supersedes** v3 plan, FRAMEWORK_v4 · **Stops** the G-D1 manual review (D-68)

**Decision (author).**
1. The primary goal is an AI reviewer of *in-race* team strategy calls that catches
   the rare calls that cost a driver heavily, judged ex-ante. Publication (ICML 2027)
   is the second goal.
2. Pre-race planning and whole-race plan alternatives are out of scope. The G-D1
   manual review is stopped: its alternatives are whole-race plans re-optimised from
   lap 1, which inherit long-range tyre-wear extrapolation (D-63, D-65) and do not
   correspond to any single call a strategist made. The 13 claims are retained only as
   an appendix contrast.
3. Harm is measured in expected championship points first and positions second; both
   are reported and either can trigger a flag.
4. Human case review uses 2024–2026 only (author familiarity). 2024 is development;
   2025 and 2026 R1–11 are test; 2026 R12 onward is ingested and sealed as the
   prospective test. 2018–2023 is used for component training and descriptive rates.
5. Wet-race crossover calls are handled last, by an LLM-monitored agentic framework
   over scenario-conditional simulation (plan §7, draft), because wet data is too thin
   for a statistical model.

**Rationale.** In-race mean team error is ~0.07 positions per decision (D-49) but ~2%
of decision points lose more than a position (D-42), so the defensible product is a
rare-flag blunder detector, not an optimiser. A competitor scan (2026-10-11) found no
work that grades real F1 team calls ex-ante with error-rate control and validation;
the closest is Pitwall (arXiv 2607.06495), which compares plans, not calls.

**What carries forward.** Intra-lap resume and timed neutralisation (D-45, D-46), CRN
branching, behaviour models (D-62, D-67), evidence cards and their checks (D-67, D-68),
leakage tests (D-15), the noise model (D-49).

**What it invalidates.** No reported number changes. FRAMEWORK_v4's audit mode is
replaced by decision-level review; v3 S1–S2 are parked.

---

## D-70 — the paper's contribution becomes a multi-agent LLM review study; review is post-race only
**Date** 2026-10-11 · **Status** active (§9 of the plan is a draft for author review) · **Source** author decisions, `PACE_F1_v5_PLAN.md` §2.1a, §6, §9
**Amends** D-69

**Decisions (author).**
1. The ICML contribution is a study of multi-agent LLM architectures reviewing real
   in-race calls, graded against the CRN simulator as oracle: hierarchical (cheap
   specialists plus a strong aggregator), peer panel with vote or debate, and a
   JEV-style decision-only cascade, compared at matched cost. The statistical
   reviewer (D-69) becomes the oracle and the non-LLM baseline.
2. **No agent predicts safety-car occurrence.** It is treated as random and enters
   only as the simulator's base-rate hazard. The neutralisation review instead asks
   whether the car could still reach the pit entry from its real track position, how
   long the SC/VSC is likely to last (a distribution, never the real end time), and
   whether the stop pays.
3. **Post-race review only.** No live monitor before submission.
4. **Development on Claude models** through the author's subscription. Final
   cross-family runs (OpenAI, Anthropic, Google, TypeSafe JEV) on the author's API
   keys, once, after the S2 freeze.
5. **No CVPR constraint.** ICML 2027 is the only deadline.

**Rationale.** A CRN simulator gives a ground truth for decision quality separated
from outcome luck, which LLM-judge research lacks. The scans (2026-10-11) found no
multi-agent jury graded this way; closest are BOXBOX (single LLMs as F1 deciders) and
Pitwall (claim checking). JEV-as-a-Judge (2609.26550) and OpenAI's Decisions API
(public beta 2026-10-06) motivate the cascade arm. Their documented weakness at
numbers is why tools compute every quantity and agents judge.

**Guard.** Simulator-generated cases (perturbed real states, planted blunders, luck
twins) are used for development, calibration and controlled experiments only;
headline results are on real decisions.

---

## D-71 — known-case set frozen; protocol fixed; precursor points, double-stacking and team scoring enter the engine
**Date** 2026-10-12 · **Status** active · **Source** author annotation (`docs/annotation/known_cases_annotation_2026-10-12.json`), round-1 review (`docs/annotation/known_cases_round1_review.md`), timing checks on `data/silver`
**Amends** D-70 item 2 · **Freezes** `docs/known_cases_v5_FROZEN.md` (plan §3 V1)

**Freeze.** 29 dry entries: 7 positive, 8 hard, 6 must-not-blame, 7 controls, 1
excluded. 13 wet entries are kept for Stage W. No reviewer output has been seen; the
reviewer is never tuned on the set, and V1 is reported case by case.

Author decisions in round 1:
* A2 is demoted to hard (mostly a pre-race plan error).
* C6 is promoted to positive.
* The B5 and W10 verdicts are corrected to error.
* W2 is hard (tyre choice is in-race strategy).
* C7 is split: C7a (VSC-1) must-not-blame, C7b (VSC-2) positive.
* N1 (Miami 2026, the Norris undercut) is added as hard.
* C11 is excluded (execution, not strategy).

Timing data corrected:
* the laps on B1, C1, C3 and K6, and the round on K3;
* the W2 compound: Norris got softs.

**Protocol (author, all as recommended):**
* contested cases → hard;
* driver overrides included;
* penalty cases screened;
* cars past pit entry → must-not-blame;
* about 25 labels a week, 40% of them a random audit;
* planted blunders and repeats in the queue;
* model numbers shown only after the author's verdict;
* timeline cards;
* media used only to nominate candidates;
* wet cases later.

**Engine changes from the annotation (plan §2.1b, §2.1c, §2.5):**
1. **Precursor decision points.** The author's C7, C8 and W1 notes point to the
   moment before the flag. C7b is confirmed in timing data: a yellow in S20 17 s
   before the VSC, Leclerc at pit entry about 5 s before it, and all four cars behind
   Norris pitted. D-70 item 2 is refined, not reversed:
   * Agents still never predict SC occurrence.
   * P(SC/VSC within t | observed precursor) is a tool estimate from 2018–2023
     race-control data. The crude first pass is 24% within 60 s, median lag 34 s,
     n = 454 yellow clusters; 19% for 2024–26.
   * Spotting the precursor is a T1 logistics task for the agent study.
2. **Double-stacking is modelled** (box-occupancy queue, "pit both" action). It was a
   screen (D-55) and a "not modelled" note (v2 plan). Without it, C3 would be
   wrongly flagged.
3. **Team calls are scored on constructors' points**, and a teammate swap by team
   order is not a loss (C2). Single-car calls keep driver points first.

**Caveats.**
* Only A1 is a team-admitted dry positive. The other positives rest on author judgement.
* Dev 2024 has only one positive, so the thresholds also use the dev-season decision population.
* Race-control timestamps lag what the pit wall sees.
* W8 (Russell) and W9 start-tyre calls need a pre-race scope check at Stage W.

---

## D-72 — S0 data and engine work: the sealed set is ingested, the precursor hazard is fitted, the shared box is modelled, and a pit-lane blocking bug is fixed
**Date** 2026-10-12 · **Status** active · **Source** `scripts/ingest_sealed.py`, `scripts/precursor_hazard.py`, `scripts/check_pit_pass_through.py`, `scripts/compare_pit_lane_fix.py`
**Implements** D-69 item 4, D-71 engine items 1–2 · **Changes** every simulator output (item 4)

1. **The sealed set is ingested (2026 R12–R17, 30 sessions, 0 errors).** Isolation:
   * a separate FastF1 cache (`data/raw/fastf1_cache_sealed`) and download log, so
     neither the silver build nor the stream builders can see it;
   * extracted tables in `data/sealed/2026_r12plus/`, with a sha256 per table in
     `manifest.json`, which is committed;
   * `pace_f1.data.sealed.assert_unsealed`, with a test over every silver and gold
     table.

   Only counts and hashes were printed. R18–R23 (to 6 Dec) can be added with the
   same command before S3; the prospective set can reach 12 races.

2. **Precursor hazard, plan §2.1b** (`pace_f1.analysis.precursor`).
   * **Precursors:** yellow onsets under green on the sub-second track-status
     stream, clustered at 60 s, and tagged from race control (double yellow; car
     stopped).
   * **Clock:** race-control messages are mapped to the session clock per race, from
     the chequered flag and the SC/VSC/red deployments: 179 races, median anchor
     spread 0.62 s. Known case C7b lands within 0.3 s.
   * **Fit:** on 2018–2023 (n = 381):

     | | ≤15 s | ≤30 s | ≤60 s | ≤120 s |
     | --- | --- | --- | --- | --- |
     | P(declared \| yellow) | 9.2% | 16.3% | 31.5% [27.0, 36.3] | 39.0% |
     | random green instant | 0.1% | 0.4% | 1.0% | 2.3% |

     The lag quartiles are 16, 35 and 51 s. Within 60 s, the follow-up is SC 69,
     VSC 46, red 3.
   * **Dev 2024 check (n = 51):** 29.4% at 60 s, inside the train CI.
   * **Model choice:** the rule picks *by kind* on dev Brier (0.2077 vs 0.2081). The
     difference is negligible: double yellow 32.1% vs yellow 30.8%.
   * **"Car stopped" is unusable:** it is tagged twice in 381 events, because those
     messages arrive later than the 20 s window.
   * **Test seasons are not scored here.** Their calibration check runs in S3.
   * The discrimination limit of D-39 stands: this is a calibrated base rate given a
     precursor, not a classifier.

3. **Shared pit box, plan §2.1c.** `RaceInputs.box_cycle_s` and `CarInputs.team_id`
   are now in the inputs builder. Real same-team stops leave max(in_gap, S) apart.
   * **Fit:** S = 6.65 s on 2018–23 (135 pairs, 2.5 s < gap < 12 s, MAD 0.80 s);
     2024 also gives 6.65 s.
   * **Excluded:** pairs under 2.5 s apart exit as close as they entered, so they
     are not real stacked services.
   * **Default:** 0, which leaves the queue off and changes nothing. v5 uses 6.65.
   * **Approximation:** a car that passed its teammate on the in-lap is not made to
     wait.
   * Exact scalar/vector parity holds.

4. **Bug: the pit lane counted as track.** The follow constraint held a car to
   "end the lap behind the car ahead". When the car ahead stopped, its end-of-lap
   time included the pit loss, so the whole train behind was dragged through its
   stop. Only an overtake roll could break free.

   Definition used: car j stops on lap L; car i was 3–15 s behind and does not stop
   on L−1..L+1; i is counted if it is ahead after L+1.

   | | real | sim before | sim after |
   | --- | --- | --- | --- |
   | 2024 R13 | 96/96 | 22.5% | 91.0% |
   | 2024 R2 | 90% | | 96% |
   | 2024 R16 | 100% | | 98% |
   | 2022–24 pooled | 97.7% | | |

   **Fix:** car i is held only to where j left the track, which is j's time minus
   its pit-lane time this lap. It is in both engines; parity is exact.
   `RaceInputs.legacy_pit_blocking=True` reproduces pre-D-72 numbers bit for bit,
   and is tested.

   **2024 replay, paired over 200 CRN worlds, 21 dry races:**
   * Spearman 0.836 → 0.836 (Δ CI [−0.035, +0.030]).
   * Finish MAE 2.16 → 2.00 (Δ −0.16, CI [−0.33, +0.02]).
   * Spearman improves in 15 of 21 races; R02, R08 and R22 get worse.

   Whole-race replay barely saw the bug. Stop-versus-position trade-offs, which are
   what the reviewer grades, were biased: stopping looked cheap in places.

   **Every pre-D-72 simulator number was computed under the bug.** This includes
   team gap and noise (D-49), leverage (D-40–D-42), exploitability, G-D1 (D-68) and
   the commit-point leverage (D-43). They are *not* silently rewritten. v5 numbers
   use the fixed engine; any pre-D-72 number v5 cites must be re-run or labelled
   legacy.

5. **Regulatory stint caps** (`configs/regulatory_stint_caps.yaml`): Qatar 2023 at
   18 laps and Qatar 2025 at 25 laps per set. Each matches the race's real maximum
   stint. `tyre_support` applies the cap after the unobserved-compound floor, which
   would otherwise allow 27 hard laps at Qatar 2025. This is needed for known case
   A1.

## D-73 — validation gates V1–V3 frozen
**Date** 2026-10-12 · **Status** active · **Source** author ("confirmed", 2026-10-12, on the proposal in this entry)
**Fills** plan §3 gate column · **Depends on** D-71 (frozen case set), D-72 (sealed set)

Frozen before any reviewer output exists. The flag threshold δ, the e-BH level q and
the grade cut-offs are still set on 2024 in S2 (plan §2.5, §2.6) and frozen by
13 Dec. These gates are then applied to that frozen reviewer.

**What counts as a flag.** A decision whose model-robust lower bound on loss clears δ
(points or positions, §2.5) under both C-own and C-typ, survives the constraint
screens and is rejected by season-level e-BH at q. A known case is flagged if any
graded decision point inside its window in `known_cases_v5_FROZEN.md` is flagged.
A flag on another call in the same race does not count. Team cases are scored on
the team (D-71). C8 is must-not-blame at the VSC point only. A case removed by a
screen (for example B5's penalty screen) counts as not flagged.

**V1, known cases** (all splits; sealed cases are added when the set is unsealed):
* positives: **at least 4 flagged**, of 7. If B5's role changes, the bar stays at 4.
* must-not-blame: **0 flagged**, of 6.
* controls: **at most 1 flagged**, of 7.
* hard: reported case by case, not gated. Confident flags in either direction are
  listed.

At a 2% flag rate a random reviewer flags fewer than one positive in expectation, so
4 of 7 separates the reviewer from chance (V5 reports this directly).

**V2, blind author review** (gated on 2025–26; 2024 is dev and not gated):
* precision: **at least 60%** of flags rated questionable or clear error.
  "Insufficient information" counts against precision.
* controls: **at most 15%** of unflagged controls rated clear error.
* Sampling and blinding follow D-71 (25 per week, 40% audit, planted items and repeats).
  Wilson intervals are reported with each rate.

**V3, prospective** (sealed 2026 R12+, including R18–R23 if ingested before
unsealing):
* flag rate **at most 2%** of graded decision points;
* precision, by the V2 protocol, **no more than 10 points below** the V2 test
  precision;
* the sealed known cases (A2, B6, C8, C9) count in V1.

**On failure.** A failed gate is reported as failed. The reviewer is not re-tuned on
test or sealed data. A changed reviewer is a new version, judged only on data it has
not seen.

## D-74 — S1 part 1: the review engine judges a call from the real race state, with ex-ante beliefs and reacting rivals
**Date** 2026-10-12 · **Status** active · **Source** this entry's code and checks (`src/pace_f1/review/`, `tests/review/`)
**Implements** plan §2.2–2.4, §2.6 · **Amends** D-73 (B5 role confirmed by the author)

**B5 confirmed** (author, 2026-10-12): Hamilton's third stop at 2026 Hungary was
unnecessary and lost track position; an in-race error. It stays positive.

**1. Real state, not a simulated one** (`review/realstate.py`). The engine resumes
after lap L from the observed race: own lap-L times (lapped cars consistent),
tyre life, who is running, and plan pointers past the real stops. A car whose
in-lap is L is in the pit lane at the instant. Its lap-L time holds only the
in-lap part of the loss, so the residual `pit loss - (in-lap - recent green lap)`
is added. Without it, Hamilton at 2024 Hungary L40 got about 18 s free. With
it, the resumed gap at L41 is 31.6 s simulated against 31.2 s real. On-track order
matches the official positions at laps 10/20/40/60 (test).

**2. Ex-ante pace** (`review/snapshot_pace.py`). The season fits see the race's
future laps, so the reviewer refits the season model's event block on laps
<= L only. Priors are the *previous* season's hyperparameters. Conditional
on them it is a Bayesian linear regression with t-weights (IRLS). It runs in
milliseconds and leaks nothing after L (test: scrambling later laps leaves the
fit identical). Wear is monotone and non-negative (HARD <= MEDIUM <= SOFT, as
v3, D-65), with the exact constrained Gaussian mode. Unconstrained, the L8 fit
at 2024 Hungary gave negative MEDIUM and HARD wear.

Known weakness: early in a race fuel burn and tyre age rise together. At L8 the
fit puts the improvement on fuel (-5.9 % ± 0.7) and wear near zero. Circuit fuel
effect is not stable across years (correlation 0.15, 83 pairs), so it cannot be
pinned from history. The ambiguity set carries the previous season's wear
instead (item 5).

**3. Rivals react, ex-ante** (`review/behaviour_vec.py`, `review/policy.py`). The
D-62/D-67 behaviour models, trained on seasons before the reviewed one, drive
every rival lap by lap from the real state. The vector engine now takes one
plan set per world (`simulate_races` list form; exact scalar parity, tests), so
all worlds advance together: 128 worlds × 50 laps in about 3 s. Behaviour draws
are common random numbers shared by every branch. Real rival plans are used
only for the hindsight view.

**4. Branches** (`review/branches.py`). Actions are STAY and PIT onto each legal
dry compound.
* C-own edits the real plan minimally. A real stop's compound can be swapped,
  or the stop deferred 1–5 laps; the deferral is picked on the selection set.
  When the team stayed out, its next real stop is pulled forward. Variants
  that break the tyre rules are repaired once or dropped.
* C-typ forces the call and lets the policy drive the focal car afterwards.
* C-best is not built yet.

**5. Valuation and tests** (`review/oracle.py`, `review/stats.py`).
* Select-then-score on independent world sets.
* Harm is points (driver, or team for two-car calls) and positions.
* Ambiguity set, all ex-ante: snapshot, wear ×0.75, wear ×1.25, previous-season
  wear.
* Per arm: a betting e-value for H0 "loss <= δ" (Waudby-Smith & Ramdas). The
  points and positions e-values are averaged (OR rule, §2.5). The robust
  e-value is the minimum over models × {C-own, C-typ}, and e-BH runs over a
  season.
* δ is a placeholder (2 points, 1 position) until S2 sets it on 2024.

**6. Engine fix.** A known timed neutralisation (`sc_until_s`) was dropped from
the end-of-lap state, so a run resumed lap by lap lost the flag after one lap.
Both engines now carry it, and a chained run equals the straight run (test).
Straight-through runs are unchanged.

**First look, B1** (2024 Hungary, Verstappen, dev; snapshot model only):
* L17, the stay-out after Hamilton's L16 undercut: no loss. Pitting on hards is
  worth about the same (10.53 vs 10.48 expected points).
* L41, no reaction to Hamilton's L40 stop: pitting for mediums is worth +1.7
  (C-typ) to +2.0 (C-own) points and about 0.5 positions on the score set.
  This is just under the placeholder δ.
* Decisions take 17–20 s per model, so screening is needed for full seasons.

**Gap-tracking drift.** Resumed at L40 with the real plans, the simulator
under-rates the late gain from new mediums by about 10 s over 20 laps. v3 wear
is no better. A resume-from-real-state calibration check (gap error at L+10)
is added to S1.

**Sealed guard.** `race_context` refuses 2026 R12+ unless `allow_sealed=True`.

## D-75 — S1 part 2: neutralisation calls, a VSC mode, decision points, the cascade; known cases kept out of development
**Date** 2026-10-13 · **Status** active · **Source** this entry's code and checks
**Implements** plan §2.1, §2.1a · **Flags as legacy** the intra-lap arms of D-45/D-46

**1. A VSC is not a safety car** (both engines, `RaceInputs.vsc_*`, `sc_until_vsc`).
The engine had one flag type: every known flag bunched the field. A VSC holds
the gaps. Measured on 2018–2023 laps:

| | lap time / green | pit loss / green (in+out lap vs non-stoppers) |
| --- | --- | --- |
| fully-VSC laps | 1.34 (n = 196) | 0.79 (laps partly under VSC, n = 116) |
| fully-SC laps | 1.45 (n = 2,232) | 0.74 (n = 38); 0.76 (n = 197) |

A known VSC now has no bunching, lap factor 1.34 and pit-loss share 0.80. The
SC keeps the calibrated effective discount (0.3, `traffic_calibration.json`).
That value matches position moments through bunching, not time, so it is not
comparable with the 0.74 above.
**That calibration predates the D-72 pit-lane fix and must be re-checked**
(item 6). Defaults reproduce the old engine exactly (tests).

**2. A flag can be declared after the resume instant** (`sc_from_s`). Lap k runs
green up to the declaration, neutralised until the lift, then green, split by
distance. The review resumes at the lap boundary and never uses per-car lap
fractions.

**Found while doing this: the D-45/D-46 intra-lap arms double the gaps on the
resume lap.**
* The engine reads `total_time` as the time at the freeze instant and charges
  only (1 − lap_frac) of the lap.
* `measure_intra_lap_leverage.place_field` set `lap_frac` but left `total_time`
  at the lap start.
* So a car g seconds behind finished the resume lap about 2g behind.
* SC bunching compressed it right after (and VSCs were bunched too), which
  probably hid most of it.
* The "intra", "intra_flag" and "timed" numbers of D-45/D-46 are legacy until
  re-run. They were pre-D-72 anyway.

**3. The neutralisation call** (`review/neutral.py`, plan §2.1a).
* **Who can still pit:** the real declaration instant and each car's real
  distance round the lap (`s_m`) against the commit point (A1 geometry).
* **Decision lap:** a car short of the commit point decides on the flag lap.
  A car past it decides on lap k+1, and only if the flag was still out when
  it finished lap k.
* **Flag length:** drawn per world from earlier seasons' events of the same
  kind (SC median 512 s, VSC 104 s, before 2024). At k+1 it is conditioned on
  the time already elapsed. Never the real end.
* **Rivals:** those past their commit point at the declaration are blocked from
  stopping on the flag lap.
* **Behaviour model:** reads `sc_now` and `vsc_now` separately.

**4. Decision points** (`review/points.py`):
* real stops;
* the 2 laps before each real stop;
* the first lap each car can react to a SC/VSC;
* the lap after a rival within 3 s (ahead or behind) stopped.

A point under a flag declared earlier carries that flag. Wet, red-flag and
lap-1/last-lap points are dropped. Hungary 2024 has 190 points, Saudi Arabia 2024
has 82 (36 with a flag). Precursor points (§2.1b) and C-best are not built yet.

**5. Cascade and batching** (`review/race.py`).
* **Screen:** every point gets one arm (snapshot model, C-own; 32 selection and
  64 score worlds).
* **Full review:** runs only if the screen loss reaches 0.5 points or 0.25
  positions, below any δ S2 can choose. It covers 4 models × {C-own, C-typ}, on
  64 + 128 fresh worlds.
* **Validity:** screened-out points keep e = 1. Full reviews use world sets
  independent of the screen, so the e-values stay valid and e-BH counts every
  point.
* **Scoring:** a call is team-scored when the teammate stopped within a lap, or
  a flag is out.
* **Batching:** all branches of an arm run as one batch (worlds × branches),
  bit-identical to one at a time (test). Screen 5 s, full 53 s; about 25 min
  per race on one core, with about 0.9 GB peak per worker.

**6. Known cases are kept out of development** (`review/known.py`). During
S1 debugging I ran two known cases with the snapshot model:
* B1 (L17, L41), reported in D-74;
* C3 (Saudi Arabia 2024, Norris under the L7 SC). The reviewer finds a loss of
  about 6 team points, which would be a false positive on a must-not-blame
  case. It is insensitive to the SC discount (5.9–6.8 points across 0.3–0.75).

Nothing was changed because of either. The VSC and declaration changes follow
timing data and the engine's own semantics. That was still too close to tuning.
From here on, development looks only at output passed through
`mask_known`, which drops every known-case (race, driver) and any team-scored
row that includes one. C3 is reported by V1 after the freeze, like every other
case.

To do from this entry:
* re-check the SC pit-discount calibration post-D-72;
* a resume-from-real-state gap-tracking check (D-74);
* precursor points;
* C-best;
* evidence card v2;
* the 2024 dev run (started 2026-10-13).

## D-76 — the SC pit discount is re-calibrated for the review engine (0.3 → 0.6); precursor points, card v2, wider ambiguity set
**Date** 2026-10-13 · **Status** active · **Source** `scripts/calibrate_flag_mechanics.py` → `artifacts/simulator/flag_mechanics/` (2018–2023 only)
**Amends** D-75 item 1, D-74 item 5

**1. The adopted SC discount favours stopping, after the D-72 fix.** For each
real SC/VSC of 2018–2023 the race is resumed from the real state before the
flag, with the real flag, real plans and season-fit pace. Simulated and real
positions are compared 5 laps after the restart, for 53 SC and 52 VSC events.
"Bias" is simulated minus real position for cars that stopped under the flag,
minus the same for cars that stayed out. Negative means the simulator is too
kind to stopping. 95% intervals resample events.

| SC discount | bias | 95% CI | | VSC discount | bias | 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| 0.15 | −0.73 | [−1.12, −0.37] | | 0.6 | −0.26 | [−0.60, +0.01] |
| **0.30 (adopted)** | **−0.43** | [−0.81, −0.10] | | 0.7 | −0.10 | [−0.48, +0.19] |
| 0.50 | −0.15 | [−0.50, +0.20] | | **0.8 (D-75)** | +0.07 | [−0.35, +0.43] |
| 0.75 | +0.25 | [−0.10, +0.65] | | 0.9 | +0.21 | [−0.25, +0.60] |

The SC bias crosses zero near 0.6. The VSC bias crosses near 0.76, matching the
time-based 0.79 of D-75. **The review engine uses SC 0.6** (`oracle.REVIEW_SC_DISCOUNT`)
and keeps VSC 0.8. The ambiguity set brackets each with values the table cannot
reject: SC {0.45, 0.75} under a published SC, VSC {0.7, 0.9} under a VSC.

`traffic_calibration.json` still says 0.3 and the archived simulator results
use it. They were pre-D-72 and are legacy already. This parameter was chosen
on training seasons only. No known case was used, and 2024 output had not been
read.

**2. Ambiguity set** (`oracle.ambiguity_models`): snapshot, wear ×0.75, wear
×1.25, previous-season wear, overtaking ×0.5 and ×2 (the traffic half of the
D-17 envelope), plus the discount pair above under a flag. That is 6–8 models
× {C-own, C-typ}.

**3. Precursor points** (§2.1b, `neutral.PrecursorSpec`, `points.py`).
* **When:** a yellow onset under green during lap k, with the car short of its
  commit point. The car is placed by its previous lap's time. Tyres must be at
  least 8 laps old with at least 6 laps to go.
* **Each world:** with the empirical P(SC/VSC within 180 s | yellow) (0.416 on
  2018–2023), a flag is declared after a lag drawn from escalated yellows
  (median 36 s), of a drawn kind (SC 58%, VSC 40%, red as SC) and drawn length.
  The other worlds stay green.
* **Merging:** a point that already carries a published flag keeps it.

No agent and no base rate predicts anything.

**4. Evidence card v2** (`review/card.py`). Contents:
* the state at the decision;
* every arm's best action and loss;
* the robust numbers;
* a hindsight view (real rival plans, season-fit pace; never used for the flag);
* the decision-vs-luck quadrant against the real result;
* screens (race-control incident within 2 laps, later retirement, fastest-lap
  stop), where any screen that fires withholds the flag;
* a placeholder grade;
* what the model cannot see.

**5. Fixes.**
* The real call is never "repaired". Stroll at 2024 Saudi Arabia never
  stopped, so his real plan breaks the two-compound rule, and the repair
  removed the very call being judged.
* A car's last lap before retiring is no longer a decision point.

**6.** The first 2024 dev run (started under D-75) was stopped after 25 points,
because it used the 0.3 discount. It restarts under this entry.

## D-77 — green-flag stops cost too much in the engine: race-informed pit loss, a mechanics correction, ±2 s in the ambiguity set; C-best
**Date** 2026-10-13 · **Status** active · **Source** `scripts/check_resume_tracking.py` → `artifacts/simulator/resume_tracking/` (fit on 2018–2023; 2024 dev check with known cases masked)
**Closes** the D-74 gap-tracking to-do

**The check.** Each dry 2018–2023 race is resumed from its real state at laps
10/20/30/40, when the next 10 laps were green, with every car's real plan. A
car's time over the window, relative to the window's median car, is compared
with reality. The quantity that matters to undercut and stop calls is the
error for cars that stopped inside the window minus the error for cars that
did not. Positive means the engine charges a stop more than it cost.

| step | ex-ante pace | 95% CI (resampling windows) |
| --- | --- | --- |
| as of D-76 | +2.64 s | [+1.77, +3.36] |
| pit loss updated on the race's own stops so far | +2.15 s | [+1.39, +2.83] |
| exclude cars in the pit lane at the window end (a check artifact: their real time lacks the out-lap, 48 cars at +15 s) and correct the prior's bias (−0.99 s) | +1.29 s | [+0.50, +1.95] |
| engine rejoin correction −1.29 s | **+0.43 s** | [−0.34, +1.08] |

Findings and what changed:
1. **The pit-loss prior is biased and blunt.** It is the median pit-lane time at
   the circuit in earlier seasons. Against the measured green two-lap loss (in-lap
   plus out-lap minus non-stoppers on the same laps) it is 0.99 s high on
   average and off by 3.3 s sd per race (109 races). The snapshot now updates it
   (normal, robust median) on the race's own green stops completed by lap k−1,
   with within-race sd 3.0 s (`snapshot_pace.observed_pit_losses`, no laps after
   the cutoff, test). At 2024 Imola the prior said 30.9 s, the race's stops
   about 27.5 s, and the update was 27.6 ± 0.7 s by lap 30.
2. **The engine still charged a stop 1.29 s too much.** The excess is flat in
   laps on the new tyre (slope +0.07 s/lap), so it is not tyre pace. It is a
   constant cost, most likely rejoining behind cars the engine holds too long.
   The engine is given the race-informed loss minus 1.29 s
   (`ENGINE_REJOIN_CORRECTION_S`).
3. **It varies by season.** After correction the yearly bias is −0.4 to +1.5 s
   on 2018–2023, and −1.44 s [−3.51, +0.12] out of sample on 2024 (63
   windows, known cases masked). Uncorrected 2024 is +0.09 s. The correction is
   kept at its training mean. The ambiguity set adds **pit loss ±2 s**, which
   brackets every season seen, so no flag can rest on the stop-cost level.

**C-best** (`branches.best_variants`, plan §2.3): each action, then the
traffic-free DP optimum from the car's own state. Tyre support is ex-ante: the
longest stint seen by lap k−1, floored at the pooled medians, regulatory cap
applied (`exante_support`). The full-race support of D-63 is hindsight at a
mid-race decision. It is shown on the card only, never used to flag.

**Run discipline.** The second 2024 run was stopped because these corrections
change green-stop verdicts. It also ran at about 22 s a point while
calibration jobs shared the machine (memory paging, with a non-PACE process
using about 0.7 GB). From here a season run goes alone.

## D-78 (2026-10-13): 2024 dev run, confirmation stage, decision model v6

**2024 dev run** (D-77 engine; 21 dry races, R9/R12/R21 wet and skipped): 2,913
decision points, 2,852 after masking known cases; 567 passed the screen. No flag
at any δ ∈ {1, 2, 3, 5} or q ∈ {0.05, 0.1, 0.2}: the largest robust e-value was
12.2 (δ = 1), while e-BH over 2,852 points needs about 28,500 at q = 0.1.
Masked losses are rare: 9 points lose ≥ 1 point on every arm, 1 loses ≥ 2.
14 points in the first five laps failed (no valid lap yet for the reference lap).

Changes:
1. **Confirmation stage** (`race.confirm_candidates`, `confirm_point`,
   `scripts/confirm_review.py`). Points whose full review loses ≥ 1 point or
   ≥ 0.5 positions on every arm are re-scored on 64/1,024 fresh worlds, arms in
   increasing order of full-review loss. The point's e-value is the confirmation's
   (min over its arms; 0 if it stopped early; 1 if not a candidate). Valid because
   the candidates are chosen on independent worlds (proof in `race.py`).
   Pilot: Hamilton 2024 R2 L7 (SC, stayed out; team-scored) loses 5.61 ± 0.21
   points, e ≈ 3e10 at δ = 2, on one arm.
2. **Tight e-value bounds.** Team bound was 25·nb + 18·(nb−1) = 68; the true
   maximum is the top-nb points (43). Positions bound nb·(N−nb). Valid before,
   now less conservative.
3. **Early-lap reference** (`snapshot_pace.pre_race_reference`): qualifying
   median × race/Q ratio of earlier seasons (1.069; 80% of races within
   [1.045, 1.086]). The 14 failed points were re-run (`scripts/retry_points.py`).
4. **Season runs launch detached** and skip finished rounds (Claude Code killed
   two runs for low system memory).

**Decision model v6** (`docs/DESIGN_v6_DRAFT.md`), author decisions:
* Incidents (a car slowing or stopping) enter as precursors from **car
  telemetry** (FastF1, 2018–2026 R1–11, `scripts/ingest_telemetry.py`). Jeddah
  2024: Stroll stopped 17 s before the yellow and 51 s before the SC.
* P(VSC/SC | incident features) from data; valuation as a curve over p with a
  break-even p*.
* **Two calls, kept apart:** the simulator call (argmax, drives the statistical
  flag) and the agent call (specialists → box/stay debate → strategist: pit or
  not, which tyre). Both are shown and compared; agents never move the e-value.
* **Agent inputs:** tool summaries and race-control text, anonymised; no raw
  telemetry. Radio after the harness works.
* No agent predicts a SC without a visible incident (D-70 kept).
* A visual platform for wrong calls comes after the agent harness.

## D-79 (2026-10-14): incident hazard from telemetry, value curves, incident points, agent harness

**Date** 2026-10-14 · **Status** active · **Source** D-78 build order steps 2–4

1. **Incident table** (`scripts/build_incidents.py`): 2,433 telemetry incidents
   in 146 races (2018–2024; 2018 R1–2 have no telemetry), each described at
   onset + 2/5/10/20/40 s with samples up to that instant, plus every car's
   place and distance to the pit entry (`incidents_field.parquet`, 2022–24 so far).
2. **Hazard model** (`scripts/incident_hazard.py`, `artifacts/incidents/`):
   P(SC/VSC/red within H s | incident features), trained 2018–23 (2,216
   incidents, 118 races), scored on 2024 (217, 22 races), race-cluster
   bootstrap. Logistic regression is the model used (the GBM overfits at
   120–180 s). Logistic minus yellow-only (the v5 assumption), Brier:
   30 s −0.021 [−0.054, −0.001]; 60 s −0.013 [−0.036, +0.008]; 120 s
   −0.021 [−0.044, −0.008]; 180 s −0.016 [−0.048, +0.003]. AUC at 180 s 0.90
   [0.81, 0.96] vs 0.83. Race fraction replaces lap and laps-left (together they
   give race length, a circuit fingerprint; Brier at 180 s 0.0875 vs 0.0910).
   **Known weakness:** a lone car stopped on the racing line before any yellow
   (17 training cases, 35% escalate); the model gives Stroll, Jeddah 2024 L6,
   p ≈ 0.14 at +5 s, rising to 0.47 once the yellow shows. An interaction term did
   not help on 2024 and was not adopted. This is where the incident analyst is
   expected to add judgement; the study measures it.
3. **Value curves** (`oracle.value_curve`): under a precursor each action's value
   is linear in p; the same worlds run with the flag forced on and off; a world
   bootstrap gives the loss band and the team call's break-even p*. Card and
   agents only; the e-value keeps select-then-score.
4. **Incident decision points** (`review.incident_points`, opt-in via
   `decision_points(..., incidents=True)`): each incident at onset + 5 s gives a
   point to every car more than 300 m short of the pit entry, tyres ≥ 3 laps old
   (lower than a yellow's 8: Jeddah's field was on 6-lap tyres), ≥ 6 laps to go.
5. **Agent harness** (`pace_f1.agents`): `claude -p` adapter with a result cache,
   run in an empty sandbox (no tools, no setting sources); anonymised fact sheet
   with cited fact ids and no outcome, hindsight, screens, e-value or grade;
   arms `single` (strategist) and `panel` (incident/tyre/position/team analysts
   on Haiku, box and stay advocates and the strategist on Sonnet). Citations and
   numbers are checked against the sheet (derived differences counted apart).
   Smoke test on one masked 2024 point: ~75 s per panel decision.

## D-80 (2026-10-14): agent pilot v2 on 2024 dev cards; blind review batch 1

**Date** 2026-10-14 · **Status** active (dev; nothing here is a reported number)

**Pilot** (`scripts/agent_review.py --tag v2`, `artifacts/agents/2024/v2/`): 15 masked
cards (the season's flags and largest robust losses), arms single/panel ×
simulator section on/off, Claude via `claude -p` (specialists Haiku, advocates and
strategist Sonnet). No errors and no bad citations; 3 unverifiable numbers in 60 runs.

| arm / sim | agrees with simulator | agrees with team | oracle loss of the agent call | s per decision |
| --- | --- | --- | --- | --- |
| single / with | 0.80 | 0.00 | 0.00 | 7 |
| panel / with | 0.87 | 0.00 | 0.00 | 59 |
| single / without | 0.27 | 0.47 | 1.19 | 8 |
| panel / without | 0.27 | 0.47 | 1.33 | 65 |

(team call on the same scale: 2.83; the sample is selected for large team losses.)
With the simulator section the agents follow it (disagreements are near-ties between
compounds); without it they mostly stay out (10–11 of 15), never take MEDIUM or
SOFT, and share the team's call about half the time. The panel adds nothing over
the single strategist here at ~9× the time. Read: on non-incident calls the value
is in the tools (plan §9 H2); the agents' test is the incident points, where the
data hazard is weak (D-79), which come next (`--incidents`, `cards_inc/`).

**Blind review batch 1** (`scripts/make_blind_batch.py`,
`docs/annotation/blind_2024_batch1.html`; key in `artifacts/review/2024/blind/`,
git-ignored): 28 items = 15 informative (3 flags, 3 incident points, 9 largest
losses) + 10 random audit (inclusion probability 10/2,854) + 1 planted blunder
(team best on the screen, shown call ≥ 3 points worse) + 2 repeats. Real names;
sheets show only what the pit wall knew; the model view is revealed after the
verdict, and a change after the reveal is recorded.

## D-81 (2026-10-15): pit-exit false incidents removed; hazard refit (supersedes D-79 §1–2 numbers)

**Date** 2026-10-15 · **Status** active · **Source** check of 54 incident points at 2024 R15 (Zandvoort, no SC)

**Bug.** 977 of the 2,431 telemetry incidents (40%) began within 60 s of the
car's own pit-out; 695 of them were cars at pit-lane speed (< 100 km/h before)
more than 8 m off the racing line, a median 0.2 s after pit-out: the exit lane
before it merges, past the pit-out timing line. They escalated 4% of the time
(25% for the rest), so they were easy negatives that inflated the hazard
model's scores, and they made bogus incident points (54 at Zandvoort).
Fix (`analysis.incidents`): for `PIT_EXIT_S` = 30 s after pit-out, a sample more
than `PIT_EXIT_OFFSET_M` = 8 m off the line is pit lane. Genuine post-stop
slowdowns on the line are kept (Albon, Imola 2024). Zandvoort 2024: 17 → 1
incident; Jeddah and Imola 2024 unchanged.

**Rebuilt table**: 1,852 incidents (2018–2024). **Refit** (train 2018–23: 1,719
incidents / 115 races; dev 2024: 133 / 22), logistic minus yellow-only, Brier:
30 s −0.035 [−0.081, −0.002]; 60 s −0.021 [−0.061, +0.016]; 120 s −0.032
[−0.075, −0.009]; 180 s −0.023 [−0.076, +0.007]. AUC at 180 s 0.82
[0.72, 0.91] vs 0.79 [0.69, 0.88]. The gain over the yellow rule is real at 30 and
120 s, smaller than D-79 reported, and not significant at the engine's 180 s.
2024 escalated more often than the training years (0.31 vs 0.19 within 180 s).
Incident points, their review and cards are rebuilt on this table; the D-79 cards
are kept aside in `cards_inc_void_d81/`. Blind batch 1 is unaffected (its three
incident items are genuine; only their revealed model numbers may move).

## D-82 (2026-10-16): author blind review batch 1; forced stops, screens, tyre sets; incident agent pilot

**Date** 2026-10-16 · **Status** active · **Source** `docs/pace_v5_blind_2024_b1_2026-10-16.json` (13 of 28 answered)

**Scores** (`scripts/score_blind_batch.py`): all 13 rated defensible. The 3 flags
(δ = 2, q = 0.1): 0 rated questionable or error (dev, not gated). Audit: 3 answered,
0 clear errors. Repeat consistent (B1-19 = B1-11). Planted blunder not caught.
Author's own call matched the team 8/11, the simulator 2/11.

**Author's points and what changed:**
1. *Damage from contact is bad luck, not strategy* (RIC, China L23). The card's
   screens never reached the season flags. Now `summarise_review` withholds a
   flag when a screen fires (`review.constraints`); race-control messages are
   matched by session time, not the leader's lap (RIC's collision was at the
   leader's lap 28, his lap 28 too, after the L23 call: the later-retirement
   screen is what withholds it).
2. *A stewards' stop-go or drive-through cannot be escaped* (NOR, Qatar L45).
   Laps from the announcement to the serving stop leave the decision pool before
   e-BH (8 points in 2024).
3. *Tyre allocation* (ALO, China: "only 1 soft and 2 mediums"). New sets left are
   now computed from the 2023+ fixed allocation minus every set first fitted new
   in practice, sprint, qualifying and the race (`review.tyre_sets`), and shown on
   cards and fact sheets. HAM, Jeddah L7 had no new soft or medium left.
4. *Team play and driver errors* (MAG slowing the field for HUL; a driver's own
   collision; no number-two driver to cover HAM): L4 context the simulator cannot
   see; left to the agents.
2024 flags after 1–2: δ = 2: 2 (HAM Jeddah L7, STR Belgium L12) + 1 withheld; δ = 1:
6 + 2 withheld.

**Incident agent pilot** (38 masked incident cards, 17 incidents, 5 escalated
within 180 s; `artifacts/agents/2024/inc_v2/`): Brier per incident, agents' p
midpoint vs the data model: panel 0.223–0.225, single 0.234–0.237, model 0.241.
A hint, not a result (17 incidents). Without the simulator section the agents stay
out 97% of the time, like the teams. Jeddah L6 (Stroll stopped on the line from
210 km/h, SC 50 s later): every arm gave p 0.10–0.30, anchored on the 13% data
hazard; the anonymised sheet hides that it is a walled street circuit. Next:
circuit facts without the name (street or permanent; earlier seasons' SC/VSC
rate here), and an arm without the data hazard to measure anchoring.

## D-83 (2026-10-21): tyre inventory and dry-race legality are review inputs

**Status** development correction; all pre-D-83 review values and flags are stale.
The author stopped the remaining 2024 blind evaluations because the suggested
compounds did not reliably reflect the tyres available before the race and the
dry-race two-compound obligation.

The cause was structural. `sim.inputs` starts a car with the weekend 8/3/2
allocation and even raises it using the car's later real race stints. D-82's
`new_sets_left` was printed on cards but did not constrain the oracle, the agent's
simulator values, or C-best. The C-typ policy could also draw a compound after
using all its modelled sets. Finally, C-own's legality repair could change the
compound at the reviewed stop while leaving its old action label.

The production reviewer requires a published pre-race tyre sheet for the focal
car. The 2024 Austria sheet is transcribed for all 20 drivers in
`data/tyre_inventory/2024_R11.json`. At each decision, the reviewer subtracts
new sets fitted earlier in the race, caps the focal car's proposed actions and
continuations at the unused sets still available, and checks that a dry-race plan reaches two
distinct compounds. It preserves an observed real call even if it used a
practice-used tyre; such a tyre is never invented as an alternative. C-typ
masks exhausted sets and requires an available second compound by the last
possible stop. C-best rejects illegal plans. A missing tyre inventory stops a
compound-specific review instead of assuming all three are available. The
fact sheet states that uncertainty.

This is deliberately conservative. FastF1 exposes whether a fitted set was
fresh, but not every returned or retained used set or its exact wear. A
published pre-race table establishes which sets existed; the model offers only
its unused new sets. A real call on a previously used tyre is kept as observed,
but its wear remains a limitation when scoring that call. Without a published
table, the weekend reconstruction is displayed for exploratory diagnosis only;
the production review abstains. The reconstruction for China Alonso is 1 soft,
2 medium, 1 hard before the race. Source for the Austria inventory:
https://content.presspage.com/uploads/2363/a274599e-3672-48b3-8b50-0b72edd44840/24r11spi-tyresetsavailablefortherace.pdf

Old arm files, season summaries, flags and cards cannot be combined with this
engine. New arm rows carry `review_version=tyre_inventory_d83`; the summary,
confirmation, card and batch scripts reject old or mixed versions. A decision
that cannot be scored is recorded as an abstention with e-value 1 so it remains
in the season's e-BH denominator.

Next: ingest the published pre-race new/used inventory for the other development
cases, model used-set wear or abstain where it changes the call, then rebuild
the 2024 review from the revised model before reading any test season. No
remaining batch 1b evaluations or test-season runs are requested at this stage.

## D-84 (2026-10-21): batch 1b comments identify a repeated unverified compound call

The author supplied `docs/pace_v5_blind_2024_b1b_2026-10-21.json`: five answers,
nine items left unanswered by design. No additional blind items were evaluated.
All five old reveal records named `PIT_MEDIUM` as the simulator call although
their displayed new-set counts showed MEDIUM 0. A used medium might have been
retained, but the old simulator neither checked that inventory nor modelled
that tyre's wear. The old recommendations therefore cannot be interpreted as
verified calls.

* B1b-01, Stroll, Imola L17: the author defends staying out because passing is
  difficult and tyre offset matters. Pirelli's Saturday 2024 report also says
  a one-stop is nearly obligatory given ~28 s pit loss and difficult passing:
  https://press.pirelli.com/verstappen-in-the-record-books-again-0/
  The old `PIT_MEDIUM` call had no verified new medium. D-83 abstains without a
  published Imola race inventory and a model for retained used sets.
* B1b-12, Norris, Imola L18: the author would consider `PIT_HARD` for an
  undercut but asks for evidence that a hard stint from L18 to the flag is
  viable, and reiterates the two-compound rule. Weekend reconstruction shows
  new HARD 0; the real L22 hard may have been a retained used set. Neither
  existence nor usable wear of an alternative L18 set is established by that
  reconstruction. Source and stint feasibility are needed before a verdict.
* B1b-13, Russell, Austria L45: the author wants the live SC state and L45
  versus L46 compared. The displayed card and race lap table show green, not
  an active SC, at L45; the real stop was L46. Pirelli's sourced inventory
  shows one new hard and no new medium left at L45. The repaired action set is
  `STAY` or `PIT_HARD` only, now covered by a regression test. Future comparison
  must value the one-lap timing difference without assuming a SC.
* B1b-11, Zhou, Italy L14: the author's `PIT_MEDIUM` preference is not yet
  verified by new-set inventory (reconstruction: new MEDIUM 0). A retained
  used medium would need a sourced count and wear estimate; otherwise abstain.
* B1b-10, Ocon, Singapore L29: the author again requests a tyre check.
  Reconstruction says one new hard and no new medium; the actual `PIT_HARD`
  needs confirmation from a published pre-race sheet before scoring. The old
  simulator's `PIT_MEDIUM` call was not supported by the new-set count.

The next source-data pass is Imola, Italy and Singapore pre-race inventories,
then used-set wear and ex-ante stint-length support. Do not infer the missing
inventories from the eventual race strategy. Existing batch 1b scores remain
stale; the nine unanswered items stay unevaluated.

## D-85 (2026-10-21): sourced race inventories and used-set abstention

Pirelli's branded pre-race race-set charts for Imola R7, Monza R16 and
Singapore R18 have now been transcribed for every driver in
`data/tyre_inventory/2024_R07.json`, `2024_R16.json` and `2024_R18.json`.
Copies of the three charts are kept beside the JSON so every count can be
audited. These replace the weekend-reconstruction counts for production
decisions at those rounds. The reconstruction was materially wrong for Norris
at Imola: it suggested two *new* softs, but Pirelli's chart shows zero new
softs, two *used* hards and one new medium at the start. By L18 the medium was
on the car, leaving no new dry set in hand. Stroll had one used hard, one used
medium and one new soft at the start. Zhou at Monza had a used medium, not a
new one. Ocon at Singapore had one new hard and one new medium before the race;
after starting on the medium, the new hard remained available at L29.
The evidence fact sheet now shows the chart's pre-race used counts alongside
the new sets left at the decision, without claiming a particular used set is
still in the garage or has a known age.

The simulator still resets tyre age to zero after every pit stop. Scoring a
real future used-set stint as if it were new would bias the baseline even when
the pre-race chart proves that compound was available. Production review now
abstains, with e-value 1, whenever the focal car's real future dry plan fits a
used set. This catches B1b-01 Stroll, B1b-12 Norris and B1b-11 Zhou before
scoring. B1b-10 Ocon and B1b-13 Russell have sourced fresh-set continuations
and remain eligible for a future revised review; no evaluation was run here.
This use of future race data can only *remove* a point from review, never add a
tyre option or make a stronger finding.

Next model task: represent specific retained used sets and their pre-race wear
in pit plans and the simulator, then establish an ex-ante feasible stint-length
range for the Imola L18 hard undercut. Neither the observed later pit stop nor
the final race stint can be used to assume the L18 option was viable. The
remaining blind evaluations stay paused. This new guard changes which points
are scoreable, so all arm rows now carry `review_version=tyre_inventory_d85`;
the D-83 artifact version is stale.

## D-86 (2026-10-21): explicit used-set age and decision-time support

Pit plans now carry a prior completed-lap age for each fitted set. The scalar
and vector engines use that age after a stop, and the behaviour rollout and
C-own branch edits preserve it. Exact scalar/vector parity is covered by a
used-hard regression test; old plans without ages retain fresh-set behaviour.

Practice stints can establish a retained used set's age only when the published
pre-race count equals the number of distinct practice sets, none has ambiguous
reuse, all have recorded tyre life, and the relevant compound has not been
fitted earlier in the race. This verifies Norris's two Imola hards at one prior
lap each. Stroll's hard and Zhou's medium fail the test; their ages remain
unknown. Norris's individual hard-set identity remains unknown but does not
affect the age because both have the same wear. The function does not inspect
a later race stint when inferring age.

For Norris at Imola L18, a used hard with one prior lap carried to the L63 flag
would reach 46 completed laps. The review's ex-ante hard-stint support at L18
is 27 laps. This is an evidence gap, not proof the stint was
physically impossible. The source chart establishes availability, but the
review's action generator, behaviour policy, and C-best planner do not yet
reserve and age specific retained used sets throughout every continuation.
The production review therefore still abstains on future used-set baselines;
Norris, Stroll and Zhou remain unscored. No remaining blind evaluation was
run. Arm artifacts now use `review_version=tyre_inventory_d86`.

Next: integrate source-backed used-set reservations into every continuation,
then reject or mark unsupported projected stints before a recommendation.
Keep the two-distinct-dry-compound rule and revalidate the focused cases
before resuming any evaluation.

## D-87 (2026-10-22): used-set reservations and Pirelli stint support

The source-backed retained used sets now enter the focal car's set inventory.
The model reserves each set at most once, assigning its verified pre-race age
to C-own variants, behaviour-policy stops and C-best DP transitions. The
behaviour policy tracks whether its current tyre is used and stops before a
verified used set exceeds the decision-time support bound. The two-distinct-
dry-compound rule still applies to both plan legality and surviving policy
rollouts. Actual future fresh/used fit flags are checked against the reserved
sets before a point can be scored. Unknown wear, or a policy world with no
verified legal spare set, causes an explicit e=1 abstention.

The D-86 generic support of 27 hard laps was inadequate for Imola. Pirelli's
pre-race strategy chart, archived at
`data/tyre_inventory/imola_2024_pirelli_strategy.jpg`, recommends switching
from Medium to Hard between L21 and L27 in a 63-lap one-stop race. The
earliest switch supports 42 race laps on a new Hard; as a tyre-age bound,
Norris's actual L22 used-Hard fit projects to 1 prior plus 41 race laps = 42.
The proposed L18 fit projects to 1 plus 45 = 46, outside that published
strategy range. This is a limit of ex-ante support, not a claim that the set
would physically fail. The sourced input is
`data/stint_support/2024_R07.json`; other events retain their prior bounds.

The Norris L18 point now passes the inventory and baseline feasibility gate,
but its early `PIT_HARD` C-own variant is withheld for unsupported duration.
The C-best traffic-free planner instead finds a two-stop `MEDIUM-HARD-HARD`
continuation for an L18 pit, reserving both one-lap-old hards; this is only a
feasible plan, not a verdict on whether the extra ~28-second stop pays off.
The evidence fact sheet now distinguishes verified used sets still available
at the decision from the chart's other retained used sets with unresolved wear.
Stroll's Imola hard and Zhou's Monza medium remain unavailable as verified
used-set alternatives because their ages cannot be established. No blind
evaluation or score was run. All old arm artifacts are stale under
`review_version=tyre_inventory_d87`.

## D-88 (2026-10-24): weekend reconstruction replaces the published-sheet requirement

**Status** active; partly reverses D-83's production rule. The author pointed
out that pre-race tyre use is in the session data. The silver lap table has
every FP1-3, sprint qualifying, sprint and qualifying stint with compound,
fresh flag and tyre life for 2024-26.

**Validation against the four transcribed Pirelli sheets** (new sets left before
the start, 20 drivers x 3 dry compounds): 218/240 counts matched with the D-83
reconstruction. Seventeen misses were at Imola, whose FP1 tyre data are corrupt
(cars open the weekend at tyre life 11-12 with no fresh flags; no other 2024-26
FP1 shows this). Monza Russell missed because Antonelli ran FP1 in his car and
that running comes out of Russell's allocation. With both fixed, the
reconstruction matches **175/180** counts on Austria, Monza and Singapore. All
five remaining misses (Austria NOR/PIA/RIC/TSU hard; Monza RUS soft, now 1 vs 0)
*over*-state the sets left: running the timing data does not record.

**Rule.** `tyre_sets.inventory_source` gives `pirelli_sheet` when a sheet is
transcribed, else `weekend_reconstruction` when (a) the weekend has a fixed
allocation (2023-25), (b) `weekend_data_ok` (fewer than three cars start FP1 on
a dry set over three laps old), and (c) any FP1 stand-in pairs one to one with
the absent race driver of that team (`fp1_stand_ins`; the stand-in's FP1 use
counts against that car). Otherwise None and the point abstains with e=1, as
before. Reconstruction counts only *new* sets: retained used sets and their
wear still need a sheet, so D-85's abstention whenever the real future plan
fits an unverified used set is unchanged. 2026's allocation is not encoded, so
2026 still abstains.

Coverage, 2024: 80 driver-races on sheets, 396 reconstructed, 0 abstaining at
the gate (Imola has a sheet). Cards record `tyre_inventory_basis`; fact sheets
already name the reconstruction as the source. Residual risk: about 3% of
reconstructed counts offer one new set that does not exist. Arm artifacts now
carry `review_version=tyre_inventory_d88`.

Next: rebuild the 2024 dev review on D-88, check the focused batch 1b cases
(Ocon Singapore L29, Russell Austria L45, Norris Imola L18 two-stop), then
resume the nine unanswered batch 1b items.

## D-89 (2026-10-26): compounds checked against OpenF1; one-option screens abstain; the model view explains

**Trigger.** Blind batch 1c (author, 2026-10-26; 9/9 defensible, "overall better
than previous batches"). On B1c-04 the author wrote "Wrong capture of the model,
ALO box for hard in this race": silver had Alonso (and Stroll) on MEDIUM for the
whole second stint at 2024 Spa; Aston Martin's debrief and OpenF1 both say HARD.
The other notes asked for the race picture behind a call: when to pit and why,
the degradation estimate, undercut, traffic on rejoin, live vs prior knowledge.

**Compound check (`data/compound_check.py`).** Every silver stint from 2023 on is
compared with OpenF1 `/stints` on its interior laps (pit-lap bookkeeping ignored).
OpenF1 is not a gold standard: in wet starts it back-fills the opening stint with
the next slick (2025 Melbourne, where Haas's recap confirms FastF1's intermediates;
2025 Spa; 2025 Miami sprint; 2023 Spa sprint). Statuses over 30,966 stints:
agree 30,329; boundary 60; unchecked 458; filled 56 (FastF1 had no compound; 2025
Miami race opening stints, 2023 Canada Tsunoda, ...); wet_kept 42 (FastF1 records a
wet-weather tyre, kept); override 2 (Spa ALO/STR, sourced, in
`data/compound_overrides.json`); **conflict 19** (dry, unresolved: kept as FastF1
but treated as unknown). 2024 conflicts: Spa RIC/TSU race stints (no published
compound source), Imola FP1 x4 (FP1 already unsound, D-88), Las Vegas FP1 x5.
`laps.parquet` keeps `compound_fastf1` and gains `compound_check`; the repair is
idempotent and runs at the end of `build_silver_tables`; `laps_clean`, `stints`,
`pit_events` rebuilt (635 lap compounds changed, all fills or overrides).
Pre-repair tables are in `data/silver/_pre_compound_check/`.

**Review gates.** A point abstains (e=1) when the focal car's race stint compound
is a conflict, and `inventory_source` is None when a practice stint of the car (or
its FP1 stand-in) is a conflict and no Pirelli sheet exists. The snapshot model
refits from `laps.parquet`, so it sees the corrected compounds; the 2024 season
fit (hindsight view only) still has the old Spa labels.

**One-option screens abstain.** 193 main and 47 incident points of the D-88 run
had a screen with only the real call (e.g. Norris Imola L18: no new sets, the used
hard pulled forward exceeds the 42-lap support, and two-stop plans are not C-own
variants). They were scored loss 0 / e=1 as if judged. The full review would not
help: C-own and C-typ use the same variant generator, and C-best (the DP optimum,
which would try the two-stop) is optimistic and never flags. They now abstain:
"no alternative the car could run under its own plan".

**Model view (`card.model_view`).** Blind-batch reveals and cards now carry: why
(best option, its plan note such as "real stop deferred to L40", gain in points
and positions, or "no option beats the team's call"); all options with expected
points and position; wear per compound in s per lap of age and new-tyre pace;
the current tyre's wear cost; the longest supported stints; sets left; stop cost,
green rejoin and gaps; the models and continuations behind the verdict. An
abstention is shown as one, not as "STAY, loss 0".

`review_version=compound_check_d89`. Next: rebuild 2024 on D-89; then undercut
recognition (B1c-05) and rejoin traffic (B1c-06) as model questions.

## D-90 (2026-10-30): 2024 on D-89; the model view reports the scored loss; blind batch 2

**2024 rebuilt on D-89** (one worker, 2026-10-26 to 27). 2,858 masked points; 333
to the full review (351 on D-88); 13 confirmation candidates (15); flags at δ=2,
q=0.1: none; at δ=1: Hülkenberg Jeddah L7 (+1.63 points confirmed, e=146 at
δ=2) and Ricciardo China L23 withheld (car later retired). Stroll Spa L12, the
largest D-88 loss (e=625), is gone: it rested on the FastF1 MEDIUM label that the
sourced override now reads as HARD. 973 of 2,927 points abstain. Cards: 15 main,
25 incident.

**The why line uses the scored loss.** An arm's options table holds means from
the selection runs, which flatter the option they pick; its loss and the grade
come from independent scoring runs. The D-89 why line read the table, so blind
batch 2 showed "no option beats the team's call" beside a graded inaccuracy
(Sainz Suzuka L34: table gap 0.00, scored loss +1.26 in the snapshot arm) and
named a different tyre from the simulator call (Bearman Jeddah L6). The why now
names the simulator call (the modal pick across variants, as the reveal does),
how many variants pick it, and the smallest scored loss over variants, which is
the grade's input; when that loss is ≤ 0 it says the scoring runs rate the
team's call no worse. The options table is labelled as selection-run means.

**Blind batch 2** (`docs/annotation/blind_2024_batch2.html`): 13 informative, 10
audit, 1 planted. Rebuilding a batch no longer excludes its own earlier key's
cases (a rebuild had drawn a fresh set). Next: undercut recognition (B1c-05) and
rejoin traffic (B1c-06), one rebuild for both.

**Batch 2 research (author's request, 2026-10-30).** Four web-research agents, given
only each item's fact sheet (never the reveal), wrote what happened next, what was
said at the time, the case for and against, and a suggested verdict with sources:
`docs/annotation/blind_2024_batch2_research.md`, shown under each sheet as a
collapsed panel (`make_blind_batch.py --research`). Their next-stop facts match
`pit_events` for 24/24 items (3 by the usual one-lap counting difference); they
found the planted item from the sources alone (no stop on the shown lap). Labels
given after reading it are **research-assisted**, kept apart from batches 1–1c's
independent labels in any precision estimate.

## D-91 (2026-10-31): goal is a preprint and open tools, by 2026-11-30; one master agent
**Status** active · **Source** author · **Amends** D-69, D-70

1. **Goal.** No conference submission: an arXiv preprint, plus a usable GitHub
   package and Hugging Face release (dataset, demo) so others can run the reviewer.
   Finish within a month: **2026-11-30**. The D-70 cross-family architecture study
   (hierarchy vs panel vs cascade at matched cost) is dropped.
2. **Agent design (author).** One master agent receives all the information about
   the decision and owns the verdict. It assigns scoped tasks to specialist skills
   and sub-agents, which return compact results to it and do not talk to each
   other; no peer panel, vote or debate. This matches Anthropic's current guidance
   (one main loop with skills and on-demand tools; sub-agents only for context
   isolation, parallel independent work, or independent verification; Oct 2026
   "fold subagents" article; Jan 2026 multi-agent guidance). Sub-agents kept:
   parallel web research (post-race), an independent checker (claims vs timing
   data and the simulator). The simulator still decides flags (D-78).
3. **Author review is triage, not coverage.** The author reviews flags, cases where
   the simulator and the research agents disagree, and a small random agreement
   sample (about 15–20 per season); research agents label the rest, and the random
   sample calibrates them (prediction-powered inference for rates).

## D-92 (2026-10-31): batch 2 answers; grades need evidence; tyre offset
**Source** `docs/pace_v5_blind_2024_b2_2026-10-31.json`, scored in
`artifacts/review/2024/blind/batch2_scores.json` · research-assisted labels

The author reviewed the 4 model-vs-research disagreements and B2-20. All 5: author
call = team call; author = simulator 0/5. Verdicts: 4 defensible, 1 questionable
(Leclerc Singapore L30, author still stays out). The model graded three of them
"mistake" (Sainz Miami L23, Norris Baku L36, Leclerc Singapore L30) and two
"inaccuracy", yet every e-value is below 1 (0.72–0.81): no evidence against the
team. The grade read only the loss size.

Author's reading: the alternatives the model prefers are not wrong; they are other
legitimate strategies. What the model must take into account is **tyre offset and
differentiation**: where passing is hard (Singapore, Miami), running longer to
take a fresher tyre into the next stint, and clean air when the cars ahead stop,
is how a car gains places later; following at the same pace never passes. B2-13
adds the rivals' side: Leclerc's Spa stop must be weighed against Piastri, who
could undercut him (P2 vs P3); B2-06 is a question of whether a yellow becomes a
VSC (the incident hazard, D-79).

The simulator already has the mechanism (dirty-air cost; pass probability rising
with the pace delta, which includes tyre age, scaled by the circuit's historical
passing rate), so the question is its strength. Next: (a) a grade requires
evidence: without it, a preferred alternative is reported as an alternative
strategy, not a mistake; (b) test whether the simulator reproduces real offset
passes on hard-to-pass circuits and recalibrate if not; (c) rival undercut threats
(B1c-05) and rejoin traffic (B1c-06); then one 2024 rebuild.

## D-93 (2026-10-31): a grade worse than "fine" needs evidence; a pass-model gap
**Source** D-92 (author, batch 2)

`card.grade`: best, fine (< δ/4), then **alternative** when the call is not flagged
(another legitimate strategy the model prefers, no evidence the team's call was
worse), and mistake / blunder only for a flagged call. "inaccuracy" is retired.
The luck quadrant's "bad call" is now the flag alone. Panel prompts use the same
scale. Old batch scores keep their recorded grades.

Found while checking the tyre-offset question: in both engines a car's chance to
pass the car ahead uses car pace plus wear by age, but not the compound's base
pace (`base_mean`), although lap times include it. A car on a faster compound gets
no extra chance to pass, so compound offsets are undervalued; this has been so
since the first commit. The traffic calibration (v3b, ≤2023) fitted one parameter
to the mean pass count per race and never checked the pass rate against the pace
gap. Next: measure the real per-lap pass rate against the tyre gap (≤2023 fit,
2024 check), add the compound term, refit, then rebuild.

## D-94 (2026-10-31): per-circuit pass model with a pace threshold
**Source** author (batch 2, "on a track such as Singapore … you can never pass"), measured

`sim/pass_model.py`. 38,738 real close pairs 2018–2024 (B within 2 s of A at the
line, green laps, no pit cycle): the v3 per-lap pass chance was about a third of
the real one at every pace gap and too flat (real: 1% / 6% / 22% / 43% / 64% for
≤0 / 0–0.5 / 0.5–1 / 1–1.5 / 1.5–2.5 s). Real passing has a track-dependent
threshold: from 1 s behind, a 20% chance per lap needs ~0.9 s at Austin, ~1.4 s
at Singapore and Hungary, ≥2.1 s at Monaco. v4 is logistic in the pace gap in s
(compound base pace now included; it was missing in both engines), with a
per-circuit offset (L2-shrunk) and closeness, fitted on seasons before the
reviewed one (`pass_model_asof_<year>.json`). Held-out log loss on 2024: 0.134
(v3 0.206); on 2025 0.124. Inside the simulator a held-up car attacks every lap,
so the intercept gets `sim_level` −2.02, bisected to the real pass count on 16
dry 2018–2023 races (`scripts/calibrate_pass_level.py`). 2024 replay of real
strategies, v3 → v4: passes per race 25.3 → 29.0 (real 27.6), Spearman 0.838 →
0.845, finish MAE 1.99 → 1.95. The overtaking ×0.5/×2 ambiguity variants now
shift the v4 odds (they scaled unused v3 parameters, which would have made them
copies of the snapshot model). Alone, v4 did not change the five batch 2 calls.

## D-95 (2026-10-31): the reviewed car takes a safety-car stop; per-circuit SC rate
**Source** batch 2 (four of five "stay out" calls at street or temporary circuits)

Two gaps made running long look worse than it is. (1) Under C-own and C-best
the reviewed car followed its plan blindly: a "stay out" branch pitted on its
planned lap even if a safety car came first, so the value of waiting for a cheap
stop was missing, and raising the SC rate made staying out look *worse*
(Leclerc Singapore L30 loss 1.67 → 2.48 at SC 0 → 0.03 per lap). The reviewed
car now carries the engine's `RivalRule` for SC only (next planned stop brought
forward under a SC when due within 8 laps; no undercut trigger); after the fix
the same loss falls 1.67 → 1.30 as SCs become likelier. C-typ was already
policy-driven. (2) One field SC rate (0.0133 per lap, ≤2023) served every
circuit; real rates differ about tenfold. `inputs.circuit_sc_rate`: the
circuit's own SC starts per lap from seasons before the race, shrunk by three
races' worth of laps to the field rate (Singapore 0.022, Baku 0.017, Hungary
0.006). Screens of the batch 2 disagreements after D-94+D-95: Sainz Miami L23,
Norris Baku L36, Norris Miami L23 now pick the team's "stay out"; Leclerc
Singapore L30 still prefers boxing (+1.33, author: questionable); Leclerc Spa
L25 still prefers staying out (+0.92; rival undercut threat, B1c-05, open).
Random VSCs are still not simulated (only a declared VSC is): a known gap.
`review_version=pass_sc_d95` (superseded by `vsc_d97` before any rebuild finished).

## D-96 (2026-10-31): the simulator sets the grade and locks it; the agent explains
**Status** active · **Source** author ("yes go ahead"), related-work scan (LLM hindsight risk) · **Amends** D-91

The master agent no longer owns the verdict. The grade (best / fine / alternative
/ mistake / blunder) is computed from the simulator's evidence and saved with a
fingerprint before any research, outcome or race-report tool can run. The master
writes the explanation and may attach a "needs expert" note with a written
reason (hidden information such as damage, a team statement, a strategy built
around a safety car); it cannot raise or lower the grade. The author's change of
a grade is stored beside the original. The checker runs on a different model
family. Reason: the language model has read coverage of 2024–26 races, so a
grade it could change would carry hindsight; a locked grade also gives the
preprint a clean statistic (how often research or the expert overturns it).
Also adopted from the scan: consecutive laps of one choice form one decision
episode, and flags are reported per episode.

## D-97 (2026-10-31): random VSC only at high-neutralisation circuits or after rain
**Source** author ("random VSC only introduced for rain races and high VSC/SC races")

Engines: `RaceInputs.vsc_prob_per_lap` / `vsc_mean_laps`; a random VSC is drawn
at the leader's line crossing when no SC or flag is out and then runs through the
published-flag path (VSC lap factor, gaps held, VSC pit discount, pit walls'
reactions). Its random streams are drawn after all existing ones, so every
earlier draw is unchanged; scalar and vector engines match straight through and
when resumed. Rule (`inputs.circuit_vsc`): a circuit qualifies when its SC + VSC
periods per race, from seasons before the race and shrunk by three races to the
field, reach the field average (2018–2023: 1.38; for 2024 Melbourne, Jeddah,
Singapore, Zandvoort, Interlagos, Imola, Mexico City, Baku, Bahrain, Montreal,
Monza); its chance per lap is the circuit's own shrunk VSC rate, the length the
field's mean (laps with status 6 per VSC). Elsewhere 0, unless rain has been
recorded in the race between the start and the decision lap
(`snapshot_pace.rain_seen`), which switches it on for that decision. Batch 2
screens: Leclerc Singapore L30 loss 1.33 → 0.92; Miami and Spa unchanged (not
qualifying), Baku still agrees with the team.
`review_version=vsc_d97`; the 2024 rebuild restarts with D-94 to D-97.

## D-98 (2026-10-31): a "rivals cover" model version; the agent layer
**Source** author's Spa note (B2-13: "we need simulation of what Piastri … might attempt"), related-work scan

**Rivals react ×3.** The behaviour-model rivals already react to stops around
them (features `ahead_pitted_prev`, `behind_pitted_prev`, `near_pitted_prev`,
learned from real races). The ambiguity set gains `rivals-react-x3`: the odds of a
rival stopping are tripled on the lap after a car within three places stopped
(`RaceInputs.rival_react_odds`, read by `review.behaviour_vec` only). A verdict's
robust loss is the minimum over model versions, so a flag must now survive rivals
that cover. Probe (64/128 worlds): Leclerc Spa L25 under C-typ, loss 3.84 → 3.10
with the version; C-own 1.23 → 1.50; the preference for staying out holds.
Adds two arms per full review. Not in the 2024 `vsc_d97` rebuild; merged before
the 2025 run, and in the final 2024 rerun. `review_version=rivals_d98`.

**Agent layer (D-96 built).** `agent/verdict.py` locks one record per decision
point with a SHA-256 fingerprint before any research or outcome tool (refuses to
relock the same review version; author overrides are appended beside the
original); decision episodes = driver × stint (× flag). `agent/tools.py`: eight
session-bound tools (list_decisions, get_decision, simulate, tyre_inventory,
circuit_card, race_timeline, outcome, expert_note); live mode refuses later laps,
`outcome` needs the race's verdicts locked. `agent/mcp_server.py` (mcp 2.x
`MCPServer`, the `agent` extra), the `plugin/pace-f1` Claude Code plugin (seven
skills; `claude plugin validate` passes), `scripts/run_master.py` (master on
Opus with a `race-researcher` helper; checker on another model), and the dev eval
set `data/eval/pace_eval_2024_dev.jsonl` (32 author labels: 27 independent, 5
research-assisted; the frozen known cases stay out).

## D-99 (2026-10-31): simulator calibration report card; Monaco 2025 rule
**Source** related-work gap G1 ("judged by our own simulator")

`scripts/calibration_report.py`: in every dry 2024 race, at 25%, 50% and 75% of
the distance, the live snapshot model replays the rest from the real state with
every team's real strategy (400 worlds, `vsc_d97` code). Against the real
classification (`docs/results/calibration_2024.md`): Spearman 0.83 / 0.91 / 0.94;
finish MAE 2.08 / 1.32 / 0.83 places; Brier win 0.019 / 0.014 / 0.011, podium
0.054 / 0.040 / 0.031, points 0.112 / 0.067 / 0.045; ECE win ≤ 0.016, podium
≤ 0.022, points 0.068 / 0.041 / 0.023. Real strategies are hindsight for the
rivals' choices, so this scores the race dynamics, not the behaviour model.

Monaco 2025 mandated at least two stops; the review cannot represent a minimum
stop count, so every Monaco 2025 point abstains with that reason
(`configs/regulatory_stint_caps.yaml` `min_stops`, `inputs.regulatory_min_stops`).
Qatar 2025's 25-lap set limit was already configured.

## D-100 (2026-11-01): first master-agent runs; method notes as a tool; skills keep eval cases out
**Source** master runs on the five batch-2 cases against the locked `vsc_d97` 2024 verdicts

The `vsc_d97` 2024 rebuild finished 2026-10-31 (271 full reviews, 12 confirm
candidates, no flags at δ=2) and its verdicts are locked (3183: 1623 best, 471
fine, 21 alternative, 1068 abstained). The master kept the locked grade on every
case (~30 s, $0.06–0.30 each). What the checker found, and the fixes:

* The checker saw only the decision state and verdict, so it rejected supported
  numbers. It now gets every tool result the master could read (not `outcome` or
  expert notes), and a rejected card gets one revision round (`--revisions`).
* A tyre misread: pre-race used sets read as sets left. `tyre_inventory` now says
  where the usable count is. `current_tyre.wear_cost_s` (the per-lap deficit to a
  new set at the current age) is renamed `slower_than_new_s_per_lap`.
* Method claims had no tool source, and the safety-car skill was wrong (a stop
  under SC costs 0.6 of a green stop in the review, not 0.3). `tools.method`
  reads the SC and VSC shares, the reviewed car's SC-stop window and the rivals'
  reaction from the code and the verdict's model versions; `simulate()` returns
  it, the skills point to it, and the checker holds method claims to it.
* Leakage: the undercut skill's worked example was the author's own note on
  B2-13 (Spa, Leclerc L25), and the card headline example was B2-08's. The card
  repeated "Ferrari stopped to undercut Hamilton", which the running order does
  not support. Both examples are gone; a unit test keeps eval cases and
  "author's review" text out of the plugin and the master prompt. Cards may not
  state a team's intent without the running order or a researched source.
* Cars on their in-lap (found by the master on B2-08, as an expert note). At the
  start of lap k, a car that pitted at the end of lap k-1 is in the pit lane on
  its new set. `realstate.real_state` already started the engine that way (out-lap
  residual, D-77), but the descriptions did not: `state_summary`, the fact
  sheet's FIELD and `race_timeline` showed those cars on old tyres at their in-lap
  gaps, which overstated the places a stop would cost (Leclerc Singapore L30: 7,
  now 5; VER rejoins 2.1 s ahead, as in the real lap-30 order). One helper,
  `realstate.pit_wall_view`, now feeds all three, with the same stop cost
  (`card.decision_pit_loss`). Verdicts and fingerprints are unchanged. The blind
  batches 1–2 showed the old field, so an author answer at a point just after
  rivals stopped saw a misleading field: 20 of the 73 items shown had a car on its
  in-lap within the field, 8 of them among the 32 answered eval cases (B1-02,
  B1-25, B1-28, B1b-10, B1c-03, B1c-04, B1c-06, B2-08). Those labels stay; the
  eval set marks them `field_inlap` so results can be checked with and without
  them.
* `method` also states the grading rules (`card.FINE_SHARE` × δ for "fine", the
  flag's e-BH test), so the card can explain a grade without inventing thresholds.
* Two review tests were stale since D-86/D-87, not broken by this work: the
  Jeddah HAM L7 test now expects the used-set abstention, and the batched-branch
  test builds variants from the inventory-limited race, as production does.

## D-101 (2026-11-01): recheck of the in-lap eval cases; how the agent eval is scored

* **Recheck batch.** The author chose to re-answer the 8 eval cases answered on
  the old in-lap field (D-100) rather than only reporting with and without them.
  `make_blind_batch.py --recheck` rebuilds them with the corrected fact sheet as
  batch `r` (`docs/annotation/blind_2024_batchr.html`, items Br-01..Br-08, order
  shuffled). The reveal adds the earlier answer and the review version it shows
  (vsc_d97); B2-08 keeps the research it was answered with. `build_eval_set.py`
  takes the newest `docs/pace_v5_blind_2024_br_*.json` export: a recheck answer
  replaces the label, the old one is kept as `first_label`, `rechecked` is set.
* **Scoring** (`scripts/score_agent_eval.py`). Grades are locked before the agent
  runs (D-96), so keeping the locked grade is a check that must be 100%, not a
  result. The eval reports: checker approval, first pass and final; escalation
  (expert notes on the cases the author found questionable or wrong, and false
  alarms on the defensible ones); and reasoning coverage. A judge on a model
  other than the master's (sonnet; the master is opus) splits the author's blind
  notes into distinct reasons and marks each covered (1), partly (0.5), missing
  or contradicted (0); the verdict itself is judged once, as overall agreement,
  not as a reason. Rates are given for all cases, without the unrechecked
  `field_inlap` cases, and for independent labels only.
* **First reading, 5 batch-2 cases (vsc_d97 cards):** locked grade kept 5/5,
  checker approval 5/5, coverage 0.67. The misses are the author's own priorities:
  B2-08 does not weigh how hard passing is at Singapore and only touches tyre
  offset; the one questionable case (B2-08) got no expert note. The full 32-case
  run waits for the final 2024 rerun and relock (rivals_d98), since the cards
  must carry the locked grades they will ship with.

## D-102 (2026-11-02): recheck answers in; 2025 incident table; method states SC duration and wear pooling

* **Recheck answers** (`docs/pace_v5_blind_2024_br_2026-11-02.json`, all 8 answered,
  none changed after the reveal). All 8 are now defensible; B2-08 moved from
  questionable to defensible ("if we pit now we are behind HAM, RUS and have no
  chance to pass them"). Own call changed on 3: B1c-04 PIT_HARD -> STAY, B1-02
  PIT_MEDIUM -> PIT_HARD, B1-28 PIT_MEDIUM -> PIT_SOFT. The eval set now has 31
  defensible, 1 questionable.
* **2025 incident points were missing.** `data/silver/incidents.parquet` was built
  on 2026-10-15 for 2018-2024 only, so the 2025 incident pass found 0 points and
  the incident cards step failed on an empty concat (chain exit 1, 17:54). The
  2025 rows are being built from the 2025 telemetry already on disk
  (`artifacts/review/2025/run_incidents.cmd`); rows for earlier years are
  unchanged, so the 2024 review is not affected. The empty 2025 incident outputs
  were moved to `artifacts/review/2025/empty_inc_20261101/`.
* **`tools.method` gains `neutralisation_duration`**: each run draws the remaining
  SC/VSC time from earlier seasons' events, conditional on time already out; the
  real end is never used (SC pool before 2024: median 512 s, 10-90% 189-773 s,
  i.e. typically 4-5 laps). The master had written that the method "does not say
  how long a safety car is assumed to last". `wear` now says the snapshot rates
  are monotone (softer never wears slower) and come out equal when the race's
  laps so far cannot separate the compounds; prior-wear uses the previous
  season's rates.
* **`run_master.py --ask`**: an expert's challenge appended to the task, answered
  in the card (output `<case>_ask.json`); the checker sees the same challenge, so
  a card citing it is not marked unsupported.
* **Finding, not yet acted on: equal snapshot wear.** At 2024 China L23 (ALO) and
  Singapore L29 (OCO) the snapshot fit returns one wear rate for all compounds
  (0.148 and 0.057 s/lap), the monotone bounds active. With equal wear the
  fastest new compound always looks better, so the simulator's call can be a
  soft run far past its supported stint (OCO: soft for 34 laps, supported 17;
  `stint_support_gaps` prunes only used-set stints). Grades held (robust loss
  0.20 and 0.14 points, both "fine"), but the simulator's call is not realistic.
  In the locked 2024 verdicts the simulator prefers PIT_SOFT over the team's
  call at 164 judged points.

## D-103 (2026-11-02): tyre realism — wear gap from the prior, stint limit on new sets; `review_version=wear_d103`

Approved by the author after the recheck ("the model needs to be more realistic";
"soft tyre cannot last 34 laps"). Two changes, then a rerun of 2024 and 2025.

* **Wear gap from the prior** (`snapshot_pace.WEAR_GAP_FROM_PRIOR`). When the
  monotone wear fit puts a gap (MEDIUM-HARD or SOFT-MEDIUM) on its bound, the
  race's laps cannot separate the compounds; the gap now takes the previous
  season's mean gap (at least 0) instead of 0 (`_constrained_mode` takes lower
  bounds). Effect is small: the season priors' gaps are small (2024 China L22
  wear % per 10 laps H/M/S 1.44/1.44/1.44 -> 1.35/1.47/1.49; Singapore L28
  0.57 each -> 0.48/0.60/0.62). It removes exact ties, not the soft's appeal.
* **Stint limit on new sets** (`branches.own_variants`). An alternative whose
  future stint runs past the ex-ante support (`exante_support`) is now pruned for
  new sets too, unless the team's own plan runs that compound at least as long
  from the decision on; used sets keep the strict D-85 rule; the real call is
  always judged as run; C-best already planned under `max_stint=support`. This is
  the change that carries the weight: 2024 Singapore OCO L29 loses "same lap,
  SOFT instead of HARD" (34 laps on a soft, support 17); 2024 China ALO L23 keeps
  its options (the team's own soft stint is 20 laps).
* `tools.method` states both (`wear`, new `stint_limits`).
* **Rerun** (`artifacts/review/run_d103.cmd`, two staggered workers, resumable):
  archives `artifacts/review/2024` -> `2024_vsc_d97` (blind keys copied back) and
  `2025` -> `2025_rivals_d98`, builds the 2025 incident table (D-102), reruns
  season, confirm, incidents, summary and cards for 2024 then 2025, and locks
  both seasons' verdicts. Planned for 2026-11-03. After it: compare the 164
  points where the old simulator preferred PIT_SOFT with the new verdicts, then
  the 32-case agent eval.

## D-104 (2026-11-02): release scope — an open in-race strategy agent harness that others can extend
**Status** active · **Source** author · **Amends** D-91 (goal unchanged: preprint + GitHub + Hugging Face by 2026-11-30)

The release is a harness, not only a set of verdicts. Three things it must do:

1. **Perform well on in-race strategy.** The simulator sets and locks every grade
   (D-96); the agent explains it or sends it to an expert. Quality is shown, not
   claimed: simulator calibration, agreement with the author's blind labels, and
   the agent eval (D-101). The task stays the review of real in-race calls with
   decision-time information only. A live mode (the same tools during a race,
   without research) is an extension point the design keeps open, not part of
   this release.
2. **Show each decision clearly.** A decision explorer: per race, every decision
   episode on a lap chart coloured by grade; one click opens the state the pit
   wall saw, the options with their expected points, the evidence for the grade
   and the agent's card. Static pages, so the same build is the Hugging Face demo.
3. **Let professionals add their own skills, and keep learning.** A team or
   analyst adds know-how as a **skill pack**: a Claude Code plugin folder with
   skills, optional eval cases, and a small manifest. Packs load next to the core
   plugin, never edit it. A pack is accepted by evidence: a validator (format, no
   leaked eval cases, no grade-changing instructions, no name clashes) and an eval
   run against the core agent on the same cases (locked grades kept, checker
   approval, escalation, coverage of expert reasons). "Learning" means three
   loops, none of which trains model weights:
   * **knowledge**: skills and packs, gated by the eval harness;
   * **labels**: expert answers and grade overrides (both kept, D-96) grow the eval
     set, which becomes the regression gate for the next agent version;
   * **models**: the simulator's models are refitted each season from earlier
     seasons only; a simulator change found through expert feedback is a D-entry,
     a new `review_version` and a rerun (as D-94..D-103).
   Every card records the **agent version** (master prompt, core skills, packs,
   model ids, `review_version`) so versions can be compared case by case.

Work order: skill-pack format, validator, `--pack` loading and agent version
(now); pack eval harness; decision explorer; then release packaging (README,
no-LLM verdict CLI, dataset card, Space), alongside the D-103 rerun and the
32-case agent eval.

**D-104 progress (2026-11-02).** Built: skill-pack format and validator
(`pace_f1/agent/packs.py`), the example pack `packs/pace-example-pack`
("traffic after the stop"), `run_master.py --pack/--tag/--skip-done` with the agent
version on every output, the pack gate `scripts/eval_pack.py`, the guide
`docs/SKILL_PACKS.md`, and the decision explorer (`scripts/build_explorer.py`
writes `site/data/<year>/`; `site/index.html` is the static page, the Hugging Face
demo). A preview on the archived vsc_d97 2024 review is published privately; the
release build waits for the wear_d103 relock. The pack gate has not been run on a
real pack yet: it needs the relocked verdicts.

## D-105 (2026-11-02): the preprint is short; experiments compare against baselines
**Status** active · **Source** author ("not a formal ICML paper ... introduction,
related work, method ... and some experiments ... select a few benchmark model or
agent to compare to")

* **Paper shape.** Introduction; related work; the harness (decision points and
  grades, the simulator that grades, the agent system with skill packs and the
  explorer); experiments; limitations and release. `paper/sections/evaluation.tex`
  and `results.tex` merged into `experiments.tex`.
* **E1, grading baselines** (`scripts/bench_graders.py`, `scripts/bench_hindsight.py`).
  Every grader answers "mistake or not" on the same points. Prior work is
  re-implemented inside the harness, so only the judging rule differs, and is
  labelled as such:
  * outcome review: at least 2 places lost net to the cars within 3 places by the finish;
  * LLM judge: the E2 llm-only arm;
  * point simulator: one version, loss at least delta, as with recommended vs executed (Pitwall);
  * hindsight re-simulation: season-fit pace, real rival plans, Heilmeier-style;
  * PACE ablations: robust loss without evidence, and one version with e-BH.
  Measures: flag rate; luck gap and luck AUC, counting only neutralisations in
  the 5 laps after the call with no warning at the call; false alarms on the
  expert's defensible calls; known cases. Preview on vsc_d97 2024: outcome flags
  27.2%, luck gap +28 points (43% vs 15%), AUC 0.64, 5/20 false alarms; PACE
  flags 0, AUC 0.54.
* **E2, agent arms** (`scripts/bench_agents.py`): llm-only, single-call (all tool
  results pasted), master-only, full. Same model for all master-type arms. One
  independent audit (a fresh checker call) counts unsupported claims for every
  arm. Plus `score_agent_eval` measures, and llm-only verdict agreement and race
  memory. About $35 for the 31 dev cases; runs after the wear_d103 relock.
* **E3** case studies (Alonso China L23, Ocon Singapore L29, Leclerc Singapore
  L30) and **E4** the example pack through the gate.

## D-106 (2026-11-02): a team of specialist helpers; the master keeps the grade's evidence
**Status** active · **Source** author ("confirm if we are multi-agent ... set tasks for
different agents to focus on different data collection instead of a master agent to
do everything")

* The agent was already multi-agent (master + one research helper + a checker on
  another model), but the master gathered every fact itself. It now leads five
  helpers, each with one narrow job, its own context and a short report; helpers of
  one stage run in parallel (`scripts/run_master.py` `HELPERS`, prompt `master.md`):
  * `rival-scout` (race_timeline, get_decision): cars around, gaps, tyres, recent
    stops, undercut threats, trains; start of every review;
  * `tyre-scout` (tyre_inventory, circuit_card, simulate): sets left, wear, how far
    each compound runs; start of every review;
  * `race-researcher` (web): what happened next and what was said; after the lock,
    for flagged or contested calls;
  * `hidden-info-researcher` (web): damage, problems, penalties, forced calls; with
    the race researcher;
  * the checker, as before.
* What stays with the master: `get_decision` and `simulate`. The grade's evidence
  and the options are never relayed through a summary, and every helper number comes
  from the same tools, so the checker can verify it. Sub-agents are used where the
  work is parallel and context-heavy, per Anthropic's guidance (D-91), not to wrap
  deterministic tools.
* E2 gets a fifth arm, `master+helpers` (no checker), and `master-only` now runs with
  no helpers and no web (`run_master(..., helpers=False)`), so the helpers' and the
  checker's contributions are measured separately. About $54 for the 31 dev cases.
  Claude Code registers all four helpers (checked 2026-11-02); a full run waits for
  the relock.

## D-107 (2026-11-03): arXiv submission details
**Status** active · **Source** author

* The author can submit. They have an arXiv account with an institutional email and
  have claimed ownership of an earlier paper in `cs.CV` (not as first author; position
  does not matter). Outside physics, arXiv endorses by archive, so `cs.AI` is covered.
* Primary category `cs.AI`; cross-list `stat.AP`, and optionally `cs.MA`.
* Licence for the paper: **CC BY 4.0**. It is irrevocable for the version; the
  arXiv non-exclusive licence would only be needed for a journal that requires a
  copyright transfer, and none is planned (D-91). Code stays MIT and published data
  CC BY-NC-SA 4.0.
* Decided later (2026-11-03): the affiliation line, the contact email printed on the paper, and
  the AI-use acknowledgement. Recorded in `paper/README.md`.

## D-108 (2026-11-03): coverage of real in-race calls — race-fitted sets, re-spaced stops, mandated stint limits, majority grade; `review_version=sets_d108`

Approved by the author after the wear_d103 results ("the real mistakes are real in
F1 and when they made such mistakes, it could be huge"; "the qatar issue more
related to in-race strategy in 2025 qatar"). Under wear_d103 PACE flagged no call
in 2024 or 2025 and judged none of the four known mistakes (known cases B1, A1, B7,
C6): 60% of 2024 points and 71% of 2025 points were not judged. Four gaps, four
changes. The δ, the q and the robust e-value rule for a flag are unchanged.

* **Sets the car fitted in the race existed** (`tyre_sets.race_fitted_sets`,
  `oracle._focal_inventory`). Without a Pirelli sheet, the weekend rebuild counts
  new sets only, and it can be wrong. Qatar 2025 had the standard sprint
  allocation (2 H, 4 M, 6 S) and a 25-lap limit per set over the weekend, yet
  VER, NOR and others show two new hards used before the race and then fit a
  "new" hard and run it up to 24 laps, which a 19-lap set could not do. The
  car's inventory is now at least the sets its own race record shows from the
  decision on: a fresh fit adds a new set when the rebuild has none left; a used
  fit adds a used set at the age the race timing gives at fitting (tyre life on
  the first lap, minus one). The set's existence and age are facts from before
  the race that the team knew; only the choice of set comes from later. A used
  fit with no recorded tyre life still abstains. This also removes the
  "used set, wear unresolved" abstention (24% of 2024 points, 32% of 2025) when
  the timing has the age.
* **Stops re-spaced after an early stop** (`branches.own_variants`). An
  alternative that brings the next stop forward (or adds a stop) kept every later
  real stop where it was. Under a per-set limit that rules out the call the pit
  wall faced: Qatar 2025 L7 under the safety car, "pit now, then once more around
  L32". Each such alternative now also comes with its later stops spread evenly
  from the decision to the finish (same stops, same compounds, the car's own
  sets). It is a plan the team could run, not the optimistic C-best.
* **A mandated per-set limit is the supported stint** (`branches.exante_support`).
  Where the rules set a per-set limit (D-72; Qatar 2023 18 laps, Qatar 2025 25
  laps), the supported stint length is that limit for every compound, since the
  tyre maker declared the sets safe up to it. Before, a medium at Qatar 2025 L7
  was supported for 20 laps only.
* **Majority grade** (`card.grade`). The grade's loss is the smallest over the
  model versions, so one version can make a call "best" while the others see a
  clear loss (2024 Hungary VER L41: 1.6–1.8 points lost in 3 of 4 full-review
  versions, a tie in the fourth). A call is now "alternative" when most versions
  see a loss of at least a quarter of δ, even if the smallest is below it. This
  adds no flag: "mistake" and "blunder" still need the e-value test.
* **Fair test.** These changes were found on the known cases, so the known cases
  are now development cases and the paper says so. The held-out checks are the
  false-alarm cases (6 must-not-blame and control cases, 13 calls the expert
  found defensible) and the author's 2025 triage labels, made after this rerun.
  Before and after numbers are reported for both.
* **Rerun** of both seasons (`artifacts/review/run_d108.cmd`, as run_d103,
  archiving wear_d103 outputs to `2024_wear_d103` and `2025_wear_d103`), then
  `scripts/after_relock.cmd`.

## D-109 (2026-11-04): the "mistake" rule — δ = 1 point, e-BH over confirmation candidates, sequential confirmation; `review_version=sets_d109`

Approved by the author before the D-108 rerun ("yes go with option1"). The D-108
smoke run on Qatar 2025 L7 showed the old rule could not flag a real mistake.
NOR lost 1.8–3.8 points by staying out in all 22 confirmation arms, yet the
robust e-value was 13 at δ = 1 and 0.26 at δ = 2. Three things stood in the way:
δ = 2 points is above the smallest loss of even a clear case; e-BH over the whole
season (m ≈ 3,300) needs e ≈ 33,000 for one flag; and 1,024 score worlds cap
how high the evidence can grow. Under this rule, NOR also gives 4.0 and 4.9
points in a small sequential smoke run (e at δ = 1 of 18,000 and 5,400). This
rule is set before the rerun and is part of `sets_d109`, which replaces
`sets_d108` (the D-108 changes stay).

* **Mistake and blunder δ** (`card.grade`, `agent.verdict`). A flag at δ = 1
  point (0.5 places) makes a mistake; a flag at δ = 2 points (1 place), the old
  δ, makes a blunder. The flag level, not the loss estimate, separates the two.
  Best, fine and alternative are unchanged.
* **Test family = the confirmation candidates** (`scripts/summarise_review.py`).
  e-BH at q = 0.1 runs over the points that reach the confirmation stage (every
  full-review arm loses at least 1 point or 0.5 places), not over every decision
  point. Validity: the candidates are chosen on screen and full-review worlds,
  independent of the confirmation worlds. Their confirmation e-values are
  therefore valid e-values given the selection. e-BH controls the false
  discovery rate under any dependence, so it holds among the candidates, and a
  point that is not a candidate is never flagged. In the wear_d103 runs there
  were 3 candidates a season, so a single flag needs e ≥ 30.
* **Sequential confirmation** (`race.confirm_point`, `race.want_more`,
  `oracle.evaluate_arm(more=...)`). Each confirmation arm starts on 1,024 score
  worlds (the D-103 set). It gets further fresh sets of 1,024 until one of these:
  - 8 sets are done;
  - its mean loss falls below 1 point and 0.5 places (it clears the call);
  - its e-value at δ = 1 reaches 1,000;
  - after two sets, its e-value is below 1.

  The selected alternative is fixed by the selection worlds, so the per-world
  differences stay i.i.d. The betting e-value is a test martingale, valid at
  this data-dependent stopping time (optional stopping). The blunder e-value at
  the same stopping time is valid for the same reason. A unit test checks that
  the stopped e-value averages at most 1 under the null.
* **Flags for the verdicts include the known cases.** The development summary
  still masks the known cases (D-71). The same test is now also run on the
  unmasked season, and only its flag lists are stored (`summary_dev.json`,
  "final"); the locked verdicts read those. Before, the verdicts read the masked
  flags, so a known case could never be graded mistake or blunder.
* **Verdict fields.** `e_robust` is now the e-value at δ = 1. `e_robust_blunder`
  is at δ = 2. `flag_level` is 0, 1 or 2, and `n_worlds` is the number of score
  worlds.
* **Fair test.** This rule was chosen after looking at the known cases (like
  D-108), so they are development cases. The held-out checks are unchanged: the
  19 false-alarm cases (must-not-blame, control, expert-defensible) and the
  author's 2025 triage labels. The paper reports the rule change and both the
  flag rate and the false flags on the held-out cases.
* **Rerun** of both seasons with `artifacts/review/run_d109.cmd` (run_d108.cmd
  renamed; it archives the wear_d103 outputs as before), then
  `scripts/after_relock.cmd`.

## D-110 (2026-11-08): flags on championship points only; places reported, never tested

Approved by the author ("decision one agreed"), after the first sets_d109 season.
2024 Baku L36 (RIC+TSU, scored as a team) was flagged a mistake on places alone:
1–3 places lost in every version, but about 0.1 points, both cars being outside the
points. The author's harm measure is championship points; places are shown beside them
(see D-71). So:

* **The e-value test uses the points differences only** (`summarise_review.point_evalues`,
  `agent.verdict._robust_e`): a mistake is a flag at δ = 1 point, a blunder at δ = 2
  points. The places loss stays on every card and verdict and still enters the
  best/fine/alternative grade as before.
* **The test family** is the confirmation candidates whose full review loses at least
  1 point on every arm (`summarise_review.points_family`). That is chosen on the full
  review's worlds, independent of the confirmation's, so validity (D-109) holds.
* **Nothing is re-simulated.** Candidate selection and the sequential stopping rule
  (`race.confirm_candidates`, `race.want_more`) stay as run under sets_d109; the points
  betting e-value is a test martingale on the same worlds, so it is valid at the same
  stopping times. `review_version` stays sets_d109; the 2024 verdicts are re-saved
  (`--relock`) from the new summary, and 2025 is saved once with this rule.
* **Amendment (same day): the confirmation steers on points too.** "Nothing is
  re-simulated" was wrong for one case. Under the combined rule, 2024 R10 PER L31's
  most lenient arm (prior-wear/own, 1.12 points lost) stopped after 1,024 worlds,
  because its places evidence passed 1,000. Its points evidence was then only 1.9.
  The stopping rule must follow the tested quantity, so candidates
  (`race.confirm_candidates`), extra worlds (`race.want_more`, `race.confirm_e`) and
  the early clear (`race.confirm_point`) now use points only. Validity is
  unchanged: the betting e-value is anytime-valid, so continuing an arm after
  looking at its evidence keeps it valid, and the extra sets are the same seeded
  worlds. 2024 confirmation is redone (`confirm_review.py --redo`), then
  re-summarised and re-saved. 2025's confirmation runs under this rule from the
  start.

## D-111 (2026-11-08): when to pit — a pit-window planner and a key-points brief (advice, never a grade)
**Status** active (prototype) · **Source** author ("at lap 20, we give options of pit at lap 25, 26, 27, 28 and reason for ranking which lap to pit is the best"; "the multi-agent will help to organize them and send the final 3-4 points to say why this decision is good/bad, and what decision we should make")

A grade answers whether the team's call was right. The author also wants the pit
wall's own question answered: from this lap, when and onto which tyre to stop, and
why, in a few points. `review/window.py`:

* **Options.** "Next stop on lap L onto compound c" for L = k .. k+8, the later
  stops keeping their compounds and spread evenly (as D-108); plus the team's own
  plan. Tyre rules, sets left and stint support prune options as in the review
  (D-85, D-103: a compound may run as long as the team's own plan runs it).
* **Values.** All options on the same worlds (CRN), under several model versions,
  rivals from the behaviour model, the published flag as in the review. Per option:
  expected points and places, loss against the best (mean, standard error, smallest
  and largest over model versions), chance of being best. **The pit window** is the
  set of options within 0.25 points or two standard errors of the best: when laps
  cannot be told apart, the answer is a window, not one lap.
* **No D-95 safety-car rule for the focal car in the planner.** Each option is an
  explicit stop lap; the rule turned "stop on lap 13" into "stop under the safety
  car" whenever one was near (Qatar 2025 NOR L7: laps 8-15 looked as good as lap 7
  with it, 3.5-10 points worse without it).
* **The brief** (`window.brief`): the decision and up to four key points, each a
  sentence filled from the numbers (value against the team's plan and how it holds
  across model versions; the flag and the cheaper stop; cars around and their
  simulated stop laps, undercut direction; tyre age and lap-time cost, stint length
  against support; rejoin traffic; cost per lap of waiting). Deterministic, so the
  checker can trace every number; the agents may reword it, never change a number
  or the order.
* **Advice, not a grade.** Nothing here is locked or tested. The best option is
  picked on the worlds that value it, so its margin leans high, and the planner
  compares exact stop laps while the grade judges the call at lap k with the stop
  free to move up to 5 laps (C-own). The two can differ (2025 Bahrain NOR L30: grade
  "alternative", robust loss 0.72; planner "2.0 points over the team's plan"), so a
  page shows the grade and the advice side by side and says which question each
  answers. Before release: select on one half of the worlds and value on the other.
* **Prototype runs** (`artifacts/bench/window/`): 4 model versions x 256 worlds,
  13-16 options, 100-120 s per decision. Bahrain NOR L30: stop now for hards
  (team: lap 32 mediums, 2.0 points worse, at least 1.7 in every version; RUS and
  LEC ahead 77%/69% likely to stop by L33-34). Qatar NOR L7: stop under the SC now
  (16 s instead of 27 s; the team's plan 6.6 points worse in every version).

## D-112 (2026-11-09): live mode — the pit-window planner on every lap, and the StratLab comparison in the same frame

**Context.** F1 StratLab (D-111 comparison) replays a race and advises every lap
in about 10 s. Our review is built on the decision-time snapshot (laps up to k-1),
so the same engine can advise live; it was only too slow (100-120 s per decision)
and run on laps partly chosen with hindsight.

**Decision.** `review.live` + `scripts/live_replay.py`: replay a race and give the
D-111 call on every lap.

* **Fast mode.** One model version (snapshot), 128 worlds; 256 under a SC/VSC,
  where stop and stay are close. About 11-20 s per lap on one process (Qatar 2025
  PIA L7: same call and margin as the full 4-version run). The brief says "give or
  take X (fast mode: one model version)" instead of the model check.
* **No hindsight in the lap choice.** `decision_points(every_lap=True)` adds every
  lap; the review's points include laps picked because the team stopped soon after.
  Each lap keeps the flag known at its decision instant: the SC/VSC commit lap and
  every later lap the flag still runs (the review's "under-flag" rule, now reached
  by every lap). Wet, red-flag and retired laps get no advice, as in the review.
* **Flag wording.** On a lap after the flag's first, the car starts the lap under
  the flag, so the cheap stop is this lap: "SC still out (for N s so far): a stop
  this lap costs about X s instead of Y s". The old "past the pit entry: the cheap
  stop is next lap" was wrong there (the simulation was right, only the sentence).
* **Close calls.** A window holding "stay out" and a stop reads "Close call: stop on
  lap L or stay out".
* **One extra stop.** When no later stop is planned, an early stop leaves a final
  stint past the data and every option was pruned (Budapest 2025 NOR, a one-stop:
  no advice before lap 27). Such an option now gets one extra stop halfway, on the
  hardest compound the data supports (review mode too, when the team's plan has no
  later stop).
* **No part of the team's plan after lap k-1.** The review keeps the team's later
  stops (C-own) and offers the team's plan, which is right for judging that plan
  but a leak for live advice (the executed plan carries later reactions). In live
  mode (`_options(live=True)`) each option finishes with the fewest further stops
  the tyre data supports (none; else one halfway, hardest supported compound
  first), "stay out" is no stop in the horizon then the same rule, and the D-103
  allowance (a compound may run as long as the team's plan runs it) is off. No
  option is "the team's plan"; the brief compares with the best option outside the
  window. When nothing can be compared the call is marked `forced` and says why
  (just stopped / no supported plan / only one supported plan), from history only.
  Bahrain 2025 NOR L30 stays "stop now for hards"; Qatar NOR L7-L9 under the SC
  all say stop.

**Comparison.** `scripts/bench_stratlab.py` scores the live call as `pace_live`
next to the full review, the team and StratLab (simulator-scored, favours us);
`scripts/bench_when_to_pit.py` adds what needs no simulator: the first stop call
under each SC/VSC, the lap-to-lap stability of the planned stop lap, and the
planned stop against the team's real stop (agreement, not quality).

## D-113 (2026-11-09): information only the team had — recorded, used by live advice, kept out of scores

**Context.** 2025 São Paulo, VER boxed on lap 7 under the VSC. The public feed had
no sign of a problem before the stop (no race-control message about car 1; lap 6
78.5 s against a field median of 78.3 s). The team radio on lap 8 gives the reason:
"So we think we picked up a front right puncture Max and that was the reason for
the box." The team saw it in its own data; a public reviewer could not. A radio
scan of the 15 StratLab-comparison cases (messages within two laps of a stop)
found no other such stop, but broadcast radio is a sample, not the whole channel.

**Decision.** `configs/team_info.yaml` records such calls: who, from which lap the
team knew, what (`kind`), its `effect` (`must_stop` or `note`), when it became
public, and a public `source` that shows the team knew. Loaded by
`review.team_info` (validated: source and effect required).

* **Live advice** uses an entry from `known_from_lap`, as the team would.
  `must_stop`: only lap k is offered, onto each compound (the planner ranks the
  tyre), no "stay out"; later stints still follow the supported-stops rule, and
  only if none is supported does the plan keep the fewest stops the rules allow
  (the brief then says the later stops are uncertain). The entry leads the brief:
  "Suspected puncture (team information, public only from lap 8). Staying out is
  not an option." Brazil VER L7: stop now for mediums, as the team did.
* **Comparisons** list these calls on their own and leave them out of every score
  (`bench_stratlab.py`, `bench_when_to_pit.py`): a forced stop is not a free
  strategy choice, for the team, for us, or for StratLab.
* **The locked review is unchanged.** Its grade of K4 (VSC stop "best") stands;
  the card can show the entry next to the grade.
* Adding an entry needs a public source; an entry without one is refused.

## D-114 (2026-11-09): tyre life is the team's to give; the tyre on the car is checked too

**Context.** Live mode (D-112) takes each compound's supported stint length from
what the race has shown by lap k-1 (D-108), floored by pooled medians and capped by
any mandated limit (D-72). Early in a race that is short, and without the team's
plan (the D-103 allowance is off in live mode) many options were pruned: in the
first full replay 28% of laps had nothing to compare (Imola PIA 44 of 61). The team
knows its own tyre life from practice long runs; a public reviewer does not.

**Decision.**
* **Team input.** `configs/team_info.yaml` takes `effect: tyre_life` with
  `max_laps` per compound (validated), from `known_from_lap` to the end of the race
  unless `until_lap` says otherwise. It replaces the decision-time support for those
  compounds in the planner (`_options(tyre_life=...)`) and in the brief's
  "supported" figure, and leads the brief as team information. No entry is shipped
  for the benchmark: the default stays the public, decision-time support, and the
  forced rate is reported as a limit of public data.
* **The tyre on the car is checked.** The support check covered only stints after
  a future stop, so in live mode "stay out, no further stop" could run the current
  set for 50 laps unchecked (Imola 2025 PIA L30: stay looked 11 points better
  whatever the hard's life). The running set must now reach its next stop within its
  support; stopping on lap k always passes. Live mode only; the locked review is
  unchanged.
* **Sensitivity, Imola 2025 PIA L30 (VSC)** (`artifacts/bench/tyre_life_demo/`):
  no team input: close call, stop L34-38; hard life 28-32: later stop; 36-45: stop
  now for hards (the team's call); 50: no further stop. The call turns on a number
  the team knows best, which is why it is an input.
* The live replay of the 15 cases is rerun with both changes (first run kept in
  `artifacts/bench/live_v1/`).

## D-115 (2026-11-09): rivals take the flag stop as often as real teams do (live advice)

**Context.** The user asked whether a stop under a VSC or safety car is valued
right when most of the field stops on the same lap. It was not. At Qatar 2025 L7
(SC) 16 of 19 rivals stopped; the behaviour model stopped 9% of them (27% by L8).
At Bahrain L32 (SC) 13 of 19 stopped; the model 12%. The rival model is trained on
earlier seasons and sees the flag, but not that a stop can cost nothing: under
Qatar's 25-lap limit, stopping at L7 needs no more stops to the finish than
staying out. So a stop "now" lost places it would not lose, and the expected
finish of the right call read about P5 (real result with the wrong call: P4).

**Decision.** Behaviour-model rivals get a floor on their stop probability under a
SC or VSC (`RaceInputs.sc_free_stop`, `behaviour_vec._free_stop`), on in live
advice only; the locked review never sets it (198 simulation tests unchanged).

* **Free stop.** Stopping at the end of lap k needs no more stops to the finish
  than staying out, with each compound's supported stint (mandated limits
  included): staying out runs the current set to its limit, then the longest-lived
  compound; stopping now fits that compound now. A set younger than 2 laps never
  stops.
* **Rates from 2018-24** (`neutralisation_events`, dry, lead lap, each compound
  capped at the race's longest stint): free stops were taken 64% under a SC
  (n=483) and 35% under a VSC (n=296); stops that were not free 24% (n=559) and 5%
  (n=533). These are floors on the model's own probability, on the same uniform
  draw, so worlds stay paired. Held-out 2025: free 85% / 36%, not free 35% / 9%.
* **Check** (128 worlds, rivals stopping on the flag lap, model vs real): Qatar L7
  9% → 62% (real 84%); Bahrain L32 12% → 66% (68%); Barcelona L55 5% → 16% (44%).
  Qatar NOR, stop now: expected finish P5.1 → P4.3.
* **Rejoin under a flag.** The planner now also reports where a stop now rejoins
  under the flag, counting, world by world, the rivals that stop on the same lap
  and lose the same flag stop (`rejoin_place_under_flag`), and how many do.
* The live replay of the 15 cases is rerun with it (the previous run kept in
  `artifacts/bench/live_v2/`).

## D-116 (2026-11-11): tyre changes the timing feed records laps after the stop; 2025 Miami re-cut and rerun
**Source** the author's 2025 triage (batch 1, `docs/pace_v5_blind_2025_b1_2026-11-11.json`): "HAM pit lap28
in this race", "this supposes to be lap 30 or lap 31" (Russell), against review points with the team's call
"box for MEDIUM" on lap 32.

* **What was wrong.** At 2025 Miami the timing feed has no tyre data on laps 1-23 and frozen tyre data on laps
  24-32; it catches up on lap 33. Every stop on laps 25-29 (12 drivers) therefore showed its tyre change on lap
  32/33, with the tyre age running on as if the car had not stopped. The pit-in and pit-out flags were right.
  OpenF1 reads the same feed and has the same lag, so the compound check (D-89) marked these stints "agree".
  The review took the team's call from the tyre change: Hamilton and Russell "boxed for mediums on lap 32"
  (really laps 28 and 29), and every car's tyres in the fact sheets and the simulated field were wrong from
  lap 25 to 32.
* **Repair** (`pace_f1.data.stint_lag`, run in the silver build after the compound check). A race session from
  2023 on is lagged when 3 or more drivers have a stop whose tyre change comes 2+ laps after the out-lap. For
  each such driver whose stops and tyre changes pair one to one, stints are re-cut at the out-laps (the lap
  after each pit-in), each stint keeps the compound the feed gave it, and tyre age counts from the stint's
  start (a first stint whose feed data starts late is taken as a new set from lap 1). The feed's values stay
  in `stint_id_feed`, `tyre_life_feed`, `compound_feed`; `stint_realigned` marks the rows. Idempotent. Only
  2025 Miami qualifies; Monaco 2025 Russell (a penalty pattern, one driver) is left as recorded.
* **Scan of all seasons.** 109 stops in 2018-2025 have a tyre change that does not follow the pit flag. In the
  reviewed seasons: 12 at 2025 Miami, 1 at 2025 Monaco; none in 2024, so the 2024 development review is not
  affected. Older lagged races (2018 China 29, 2020 Austria 33, smaller counts elsewhere) are training data
  only; repairing them would mean refitting priors and policies, so they are a limitation, not fixed now.
* **Rerun** (`artifacts/review/redo_2025_d116.cmd`, no AI): 2025 R6 main, confirmation and incident review
  redone, summary, cards and 2025 verdicts relocked; the E5 live replay of Albon at Miami redone and the E5
  numbers and figures rebuilt; 2025 calibration, hindsight (Miami rows), graders, explorer, known cases and
  paper numbers rebuilt. Silver backups in `data/silver/_pre_stint_lag/`; old R6 outputs in
  `artifacts/review/2025/_pre_d116/`. `review_version` is unchanged (`sets_d109`): the code did not change,
  one race's data did.
* **Triage.** Batch 1 items B1-01 (Russell L32), B1-02 (Stroll L31) and B1-11 (Hamilton L32) were answered on
  the wrong state. They go to a recheck batch after the rerun, as in D-101.

## D-117 (2026-11-22): 2026 R12–R17 opened for the most-criticised pit calls
**Date** 2026-11-22 · **Status** active · **Source** `scripts/unseal_2026.py`, `docs/top10_2026_protocol.md`

* **Why.** The author asked for PACE's view of the ten most-criticised 2026 pit calls, chosen from press
  coverage under a rule written before the search (`docs/top10_2026_protocol.md`). Three of the ten are in
  the sealed set (Monza R13, Madrid R14, Singapore R17). The list was frozen (commit 1036006) before any
  sealed row was read. The reviewer is the frozen paper version (`review_version` unchanged).
* **What.** Hashes checked against the manifest of 2026-10-13 (all 8 match); silver backed up to
  `data/silver/_pre_unseal/`; the sealed sessions copied into the main FastF1 cache and download log; the
  raw-level tables appended, new laps through the same D-89 compound check (30/30 sessions matched to
  OpenF1) and D-116 stint-lag check (none re-cut); derived tables rebuilt by the normal builders; every
  pre-existing row verified unchanged (`unseal_2026.py verify`). `SEALED_FROM` moves to (2026, 18): later
  rounds still go to the sealed set.
* **What it costs.** D-38's two pre-registered splits were to be tested on the races after R11. Rounds 12–17
  are now read for ten calls only, not for neutralisation effects; the D-38 test is still run as registered,
  but it should be reported as run after the set was opened for this purpose.
* **Season fit and geometry.** The 2026 season pace model (`bayes_v2_2026`) was fitted on R1–R11 only; it is
  refitted on R1–R17 with the same code (old fit kept in `artifacts/pace_models/_bayes_v2_2026_r1-11_pre_d117`).
  Pit-commit geometry for R12–R17 comes from `build_commit_geometry`'s per-race code
  (`artifacts/review/geometry_2026.py`; the script's fork pool does not run on Windows).
* **No incident points for 2026.** The telemetry incident detector, run on 2026 R1–R11 for the first time,
  finds 661 "incidents" at Hungary, nearly all at one place on the lap (91% of the lap, about 89 km/h, many
  drivers): a slow point of the 2026 cars, not stopped cars. It is not valid on these cars, so 2026 is
  reviewed without incident points (the main review does not read them; incident points are never flagged).
  The 2026 files are kept in `data/silver/_incidents_2026_unvalidated/`; the incident tables are as before.
* **2026 tyre allocation encoded.** The first review pass abstained on every 2026 point ("pre-race tyre
  inventory unavailable"): `review/tyre_sets.py` knew the fixed weekend allocation only for 2023–2025. 2026
  keeps it (13 dry sets 2H/3M/8S; sprint weekends 12 sets 2H/4M/6S), per Formula1.com's Pirelli tyre
  previews for Australia and Miami 2026, so `YEARS` now includes 2026. Outputs for 2023–2025 are unchanged.
  The weekend reconstruction (175/180 against Pirelli sheets on earlier seasons) has no 2026 sheet check.
  Monaco's two-stop rule was dropped for 2026 (sporting regulations issue 5), so no per-race rule is added.

## D-118 (2026-11-22): the live shortlist, one or two calls for the strategist
**Date** 2026-11-22 · **Status** active · **Source** `src/pace_f1/review/shortlist.py`, `scripts/top10_shortlist.py`

* **Why.** The author's point on Hungary 2026 (Hamilton, L56): the job of PACE at the pit wall is to narrow the
  choice to one or two ways. Moving a stop by a few laps does not change the decision, while not stopping might
  help even when the tyre data is thin. The review's C-own arms never test skipping a real stop (`own_variants`
  only defers it), and the robust minimum then took a C-own arm, so the stop was graded best.
* **What.** A layer over live mode. Options with the same number of further stops are one call. The main call is
  the best option the data supports, so it is live mode's call. The second call is the best option with a different
  number of further stops, if within 1 point or better. It may run up to 25% past the supported stint and is
  marked as thin data; it never leads while a supported option exists. If nothing fits, the limit widens to twice the
  supported stint on the hardest tyre only, and the call is marked far past the data.
* **What does not change.** `advise`, the E5 results, the review, its grades and the locked ten-call labels. On the
  ten calls the main call equals the stored live call on all 6 cars with a supported plan.
* **Result, ten calls (11 cars, 3-52 s each, no API).** Hungary is the only car with two calls: stop for softs, or
  stay out to the finish (+3.4 points, +1.6 if tyres wear 25% faster; 40 hard laps against 35 supported). 5 cars
  had no supported plan and now get a call marked thin or far past the data.
* **Limits.** The 25% and 2x limits are design choices, not fitted or tested on a season. Steady wear flatters
  long stints. A direct C-own test of no further stop at Hungary (256 worlds, 11 versions, scored over both Ferraris)
  gave +0.7 to +3.0 points; it is a check made after seeing the result, so the locked label stays. The C-own gap
  applies to all real stops in 2024-25 and is stated in the paper's limitations; fixing it means a rerun.

## D-119 (2026-11-23): the instant incident call, and a grade for every criticised call
**Date** 2026-11-23 · **Status** active, first version · **Source** `src/pace_f1/review/instant.py`, `scripts/instant_replay.py`, `scripts/top10_lowconf.py`

* **Why.** The author: PACE must catch an incident when it happens, not at a lap boundary (Norris, Madrid 2026), and
  must not answer "not judged" on a call the whole paddock argued about (Norris, Miami 2026).
* **Incident call.** Each lap, background tables hold each car's best stop-now and stay-out values with and without a
  flag. A car at a crawl for 1.5 s (or below half its own normal speed for 8 s) raises an alert. The incident model gives
  P(flag within 180 s); the call is the p-weighted value. BOX or STAY needs a gain of at least 2 standard errors,
  otherwise WAIT. That bar was set before the Madrid replay and was not changed after it.
* **Madrid result.** Stroll's slowdown began at 4845.0 s; alert at +1.5 s; call update 25 ms (max 98 ms); Norris's last
  chance (commit point) at +38 s; VSC at +42.6 s. **No firm BOX for Norris:** the lean was +0.08 to +0.21 points with a
  standard error of 0.12 to 0.15. Antonelli got a firm BOX at +6 s, which later fell back to WAIT. With hindsight (real VSC
  times, rivals on real plans), boxing on L14 is worth +3.7 points (+2.8 to +4.6 over 11 versions), win chance 42% to 92%.
  Likely cause, not tested: the flag tables average over lags up to 180 s, while the value depends on the flag arriving
  before the car reaches the pit entry.
* **Detector limits.** On the seven ten-call races: 17 alerts, 9 followed by a flag within 180 s. It missed the Austria and
  Hungary flags and 2 of 3 Monza flag entries. Its rules (pit guard, feed check, field filter) were set on these same races,
  so it has no held-out test. The Hungary 2026 position feed freezes and jumps, which caused the earlier false alerts.
* **Speed.** Tables took about 2 minutes per car per lap on this PC, so it can cover one or two cars, not the field.
* **Low-confidence grades.** The four "not judged" cars get the same review with a wider tyre limit (x1.25, then x2 on
  the hardest tyre, then the least-worn weekend used sets). Results: Miami NOR best, Australia HAM alternative, Australia
  LEC best, Monza RUS best. These limits were chosen after seeing the abstentions. The locked labels stay in `top10.json`.

## D-120 (2026-11-26): the decision map — the best decision and when, for one car in one race
**Date** 2026-11-26 · **Status** active, first case (Madrid 2026, Norris) · **Source** `src/pace_f1/review/decision_map.py`, `scripts/decision_map.py`

* **Why.** The author: grading the call at the criticised lap cannot find an earlier error, because once the chance is
  gone the team's later call is often the best one left. Madrid shows it: the L15 stop was right, because L14 was missed.
  So each case answers "what was the best decision, and when", then "could it be known at that moment".
* **Best with hindsight.** The race as it went: the real flags at their real times and no random ones, real retirements,
  rivals on their real plans. The car's stop moves to every lap from L2, onto each tyre, then one stop or two to the
  finish. A stint may run as long as the longest one on that tyre in this race. Each option starts from the real state
  at the end of the lap before it leaves the real race, and is valued against the team's plan on the same worlds.
* **Could it be known.** Live mode lap by lap, and the in-lap incident call (D-119), with a new decision-time tyre limit:
  the 95% point of race stints on each tyre in earlier 2026 dry races (Madrid: soft 27, medium 36, hard 46), never
  below the race so far. The 95% point was chosen after seeing that the 90% point (hard 40) is below Norris's real
  43-lap hard stint, so it needs a held-out test. Optional input (`shortlist(..., tyre_limit=)`,
  `precompute(..., tyre_limit=)`); nothing that ran before changes.
* **Madrid, Norris, best with hindsight (256 worlds, 52 s).** Box on L14 for hards and run to the finish: +4.6 points
  against the team's plan (se 0.24), +3.7 to +5.8 over 11 model versions, simulated win chance 38% to 100%. Every other
  lap is within 0.2 points of the team's plan or worse. Boxing on L14 and stopping again later is worth -0.05: the old
  limit (hard 27 laps) forced that second stop, which is why D-119 found almost no value in boxing.
* **Real-data check, no simulator.** Norris led Antonelli by 6.2 s after L13; Antonelli boxed under the VSC on L14,
  Norris on L15 after it, and was 15.7 s behind after L16 (21.9 s lost). He gained 10.6 s back and finished 5.1 s behind.
* **Limits.** The simulator gives the team's real plan 20.4 points and a 38% win, against the real P3 (15 points): it is
  kind to Norris after the late stop, so the size of the gain is uncertain; the direction agrees with the real gaps.
  Starts from L2-L4 give unsteady team values (8 to 23 points). Only one known flag per race is supported so far.
* **Madrid, Norris, could it be known (live, season tyre limit).** At the end of each green lap PACE planned one stop
  for hards: around L11-L14 from L2-L6 and L10, L16-L17 from L7-L11, L13 from L12, L14 from L13 (decision for L13),
  then L18 at the end of L13 (decision for L14, before Stroll slowed). So without the incident it would not have
  boxed on L14. In-lap call (D-119 replay, bar unchanged at 2 s.e.): the lap-14 table now holds two one-stop plans,
  box now or box on L15 (171 s to build). WAIT from the alert; firm **BOX at +32.5 s**, 219 m before the commit point,
  5.5 s before the last chance, and held to it (decision 28 ms). Expected gain only +0.09 points (se 0.04): in most
  simulated worlds either no flag comes or the VSC is still out when the car reaches the pits on L15, so the stop on L15
  is just as cheap. In the real race the VSC ended before that. Next: show the downside and the upside of boxing now
  (how often it loses or gains a point), not just the mean, since boxing now costs almost nothing.

## D-121 (2026-11-26): the decision map on all ten calls; hindsight means the whole race
**Date** 2026-11-26 · **Status** active · **Source** `review/decision_map.py`, `scripts/decision_map_all.py`, page `site/top10_2026/review_build.py`

* **Changes to D-120.** (1) Races with several flags: the engine holds one known flag per world, so the run stops on the
  green laps after each flag (`flag_swap_laps`, three tries) and each world loads the first real flag not yet ended
  (`_load_flag`). Checked: race length moves toward the real one (Australia 4950 -> 5008 s, real 5068). (2) "No further
  stop" is an option where the tyre limit allows it; `stop_lap=None` tries an extra stop on every lap. (3) **Hindsight
  uses pace and wear fitted on the whole race** (`fit="race"`), not the fit up to the lap before; every map also reports
  the team plan's simulated points against its real points. (4) A car with no new set left gets its least-worn weekend
  sets (`USED_SETS`, Monza RUS; low confidence, as in the old grade). (5) Live laps: up to the best lap and the
  criticised lap, two laps before each.
* **Results (256 worlds, 11 or 13 versions).** Missed in every version: Madrid NOR L14 +6.6, Australia HAM L12 +5.8 and
  LEC L12 +5.5, Miami NOR L6 (the SC, not the undercut on L26: +0.4) +5.3, Austria ANT +4.9 (L52 under a VSC nobody could
  see; L40 +2.7 without it), Austria VER L40 +3.9 (L44 +1.2). Hungary HAM: no further stop +0.9 (8 of 11 versions).
  Team's plan best: Miami VER (every other choice -3.3 or worse). Simulated team points match the real result within 1.1
  on 7 of 11 cars.
* **Where the map is doubtful.** Singapore HAM (simulated 14.5 points, real 8; Leclerc, who stopped, gained 43 s) and
  Monza HAM and RUS (map says any extra stop loses 4 to 23 points; Antonelli's real VSC stop cost 13.8 s and gained 30 s
  on Hamilton). Two inputs: one straight-line wear rate per tyre for all cars (no late fade), and a VSC stop charged 80%
  of a 28.8 s Monza stop where Antonelli's cost about half. Not changed: the engine is locked for the paper.
* **Live mode against the best decision.** Agrees: Hungary (stay out, L54-56), Australia LEC (stop now, L12 VSC), Austria
  VER (stop now, L40), Madrid (stop L14 planned from L13). Misses: Miami NOR and VER under the L6 SC (the 51-lap hard
  stint is over the round-4 season limit, 46), Australia HAM (round 1 falls back to the pre-season limit).

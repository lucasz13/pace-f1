# E5: PACE live advice vs F1 StratLab and the teams (2025, 15 race-car cases)

64 free calls graded by the review and scored for every caller (simulator-scored; favours PACE).

| caller | points lost per call | 95% CI | best option | misses > 1 pt | agrees with team |
| --- | --- | --- | --- | --- | --- |
| Team (real call) | 0.35 | 0.19 to 0.53 | 64% | 8 | 100% |
| PACE review | 0.07 | 0.02 to 0.15 | 89% | 1 | 47% |
| PACE live | 0.18 | 0.10 to 0.28 | 67% | 3 | 59% |
| StratLab, no LLM | 0.44 | 0.25 to 0.66 | 56% | 9 | 52% |
| StratLab, LLM | 0.30 | 0.16 to 0.47 | 62% | 8 | 55% |

Paired differences (first minus second; positive = second loses fewer points):

- sl_llm-pace_live: +0.12 (95% CI -0.03 to +0.30)
- team-pace_live: +0.17 (95% CI -0.00 to +0.37)
- sl_nollm-pace_live: +0.26 (95% CI +0.08 to +0.48)
- sl_nollm-sl_llm: +0.14 (95% CI -0.03 to +0.34)
- pace_live-pace: +0.10 (95% CI +0.04 to +0.17)

Live mode: 901 laps; forced (nothing to compare, excluding just-stopped) 297 (33%); no advice 3; median 9.2 s per lap (green 9.0 s, under a flag 42.1 s).
StratLab LLM: 905 laps, 11.9 s per lap, about $8.08 at third-party list prices (USD per million tokens), not OpenAI's page; no LLM: 0.32 s per lap.

## When to pit (no simulator)

15 race-car cases, 930 laps.

## 1. First lap each calls a stop under a SC/VSC

| race | car | flag | team stopped | PACE live | StratLab no-LLM | StratLab LLM |
| --- | --- | --- | --- | --- | --- | --- |
| R4 | ANT | SC L32-32 | 32 | 32 | - | - |
| R4 | ANT | SC L34-35 | - | 34 | - | 34 |
| R4 | NOR | SC L32-32 | 32 | 32 | - | - |
| R4 | NOR | SC L34-35 | - | 34 | - | 34 |
| R6 | ALB | VSC L28-29 | - | - | 29 | - |
| R6 | ALB | VSC L33-33 | - | - | - | - |
| R7 | PIA | VSC L29-31 | 30 | - | - | - |
| R7 | PIA | SC L46-53 | - | - | - | 48 |
| R9 | VER | SC L55-60 | 55 | 55 | - | 58 |
| R10 | BEA | SC L66-69 | 66 | - | - | 67 |
| R21 | ALB | SC L2-5 | - | - | 2 | 2 |
| R21 | ALB | VSC L7-8 | - | - | 7 | 8 |
| R21 | PIA | SC L2-5 | - | - | 2 | 5 |
| R21 | PIA | VSC L7-8 | - | - | 7 | 7 |
| R21 | VER | SC L2-5 | - | - | 2 | 4 |
| R21 | VER | VSC L7-8 | 7 (puncture, team info) | 7 | 7 | 7 |
| R22 | HAM | VSC L2-3 | - | - | 2 | - |
| R22 | HAM | VSC L15-16 | - | 15 | 15 | - |
| R23 | NOR | SC L7-10 | - | 7 | 8 | 9 |
| R23 | PIA | SC L7-10 | - | 7 | 8 | 8 |
| R23 | VER | SC L7-10 | 7 | 7 | 7 | 7 |

## 2. Plan stability on green laps (planned next-stop lap, lap to lap)

| who | lap pairs | mean change (laps) | unchanged |
| --- | --- | --- | --- |
| PACE live | 363 | 1.27 | 0.23 |
| StratLab no-LLM | 0 | None | None |
| StratLab LLM | 807 | 2.96 | 0.44 |

## 3. Planned stop vs the team's real next stop (green, within 10 laps of it)

Agreement with the team, not quality.

| who | laps | median gap (laps) | within 2 laps | mean signed gap (laps) |
| --- | --- | --- | --- | --- |
| PACE live | 214 | 3.0 | 0.49 | -1.9 |
| StratLab no-LLM | 0 | None | None | None |
| StratLab LLM | 291 | 3.0 | 0.43 | 1.0 |


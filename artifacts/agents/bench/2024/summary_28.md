# E2 agent arms, 2024

Up to 28 dev cases (each arm: those it has a card for); master-type arms on claude-opus-5-5, checker, audit and judge on claude-sonnet-5-5/claude-sonnet-5-5.

| | llm-only | single-call |
|---|---|---|
| cases | 28 | 28 |
| cards | 28 | 28 |
| keeps locked grade | 46% | 100% |
| checker approves, first pass | 0% | 46% |
| checker approves, final | 0% | 46% |
| expert note when author says questionable/wrong | 0/0 | 0/0 |
| expert note when author says defensible | 28/28 | 13/28 |
| reason coverage (mean) | 0.65 | 0.58 |
| cards contradicting an author reason | 4 | 1 |
| judge: overall agrees | 54% | 46% |
| cost (USD) | 2.32 | 3.45 |
| unsupported claims per card (audit) | 4.96 | 1.04 |
| cards with no unsupported claim | 0/28 | 13/28 |
| verdict = expert's | 23/28 | nan |
| remembers the real race | 17/28 | nan |

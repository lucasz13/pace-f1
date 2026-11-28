# E2 agent arms, 2024

Up to 12 dev cases (each arm: those it has a card for); master-type arms on claude-opus-5-5, checker, audit and judge on claude-sonnet-5-5/claude-sonnet-5-5.

| | llm-only | single-call | master-only | master+helpers | full |
|---|---|---|---|---|---|
| cases | 12 | 12 | 12 | 4 | 12 |
| cards | 12 | 12 | 12 | 4 | 12 |
| keeps locked grade | 67% | 100% | 100% | 100% | 100% |
| checker approves, first pass | 0% | 42% | 33% | 50% | 50% |
| checker approves, final | 0% | 42% | 33% | 50% | 83% |
| expert note when author says questionable/wrong | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| expert note when author says defensible | 12/12 | 2/12 | 2/12 | 1/4 | 2/12 |
| reason coverage (mean) | 0.77 | 0.71 | 0.77 | 0.88 | 0.73 |
| cards contradicting an author reason | 2 | 1 | 0 | 0 | 1 |
| judge: overall agrees | 75% | 83% | 83% | 75% | 83% |
| cost (USD) | 1.0 | 1.57 | 2.67 | 1.54 | 6.0 |
| unsupported claims per card (audit) | 4.58 | 1.25 | 1.17 | 1.25 | 0.17 |
| cards with no unsupported claim | 0/12 | 5/12 | 4/12 | 2/4 | 10/12 |
| verdict = expert's | 12/12 | nan | nan | nan | nan |
| remembers the real race | 7/12 | nan | nan | nan | nan |

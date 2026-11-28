# Review dev summary 2024 (known cases removed)

2858 decision points after masking (2927 before) and removing 8 penalty-serving points; 225 passed the screen to the full review; 2 were confirmation candidates. E-values from the confirm stage; e-BH over confirmation candidates.

| δ points | family | max robust e | flags q=0.05 | flags q=0.1 | flags q=0.2 |
| --- | --- | --- | --- | --- | --- |
| 1.0 | 2 | 1.0 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 2.0 | 2 | 1.0 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 3.0 | 2 | 1.0 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 5.0 | 2 | 1.0 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

Largest robust losses (points):

| round | driver | lap | why | actual | screen best | robust loss pts | pos | confirm loss pts | pos | e (δ=1) | e (δ=2) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | PER | 31 | stop | PIT_MEDIUM | PIT_SOFT | +1.40 | +0.91 | +1.05 | +0.82 | 0.903 | 0.554 |
| 3 | LEC | 9 | stop | PIT_HARD | STAY | +1.11 | +0.46 | +0.97 (stopped) | +0.59 | 0 | 0 |
| 10 | PER | 30 | window | STAY | PIT_HARD | +0.89 | +0.69 |  |  | 1 | 1 |
| 6 | PIA | 40 | stop | PIT_MEDIUM | STAY | +0.88 | +1.02 |  |  | 1 | 1 |
| 14 | LEC | 25 | stop | PIT_HARD | STAY | +0.84 | +0.19 |  |  | 1 | 1 |
| 3 | RUS | 8 | stop+undercut | PIT_HARD | STAY | +0.61 | +0.38 |  |  | 1 | 1 |
| 7 | PIA | 22 | window | STAY | PIT_HARD | +0.49 | +0.08 |  |  | 1 | 1 |
| 6 | HUL | 28 | stop+neutral+precursor | PIT_MEDIUM | STAY | +0.45 | -0.30 |  |  | 1 | 1 |
| 1 | TSU | 12 | window | STAY | PIT_HARD | +0.45 | +0.14 |  |  | 1 | 1 |
| 11 | PER | 51 | stop | PIT_MEDIUM | PIT_HARD | +0.44 | +0.15 |  |  | 1 | 1 |
| 7 | VER | 22 | window | STAY | PIT_HARD | +0.43 | +0.09 |  |  | 1 | 1 |
| 1 | ALB | 12 | undercut | STAY | PIT_HARD | +0.42 | +0.36 |  |  | 1 | 1 |
| 4 | HUL | 33 | stop | PIT_HARD | PIT_MEDIUM | +0.42 | +0.19 |  |  | 1 | 1 |
| 1 | PIA | 11 | window | STAY | PIT_HARD | +0.40 | +0.19 |  |  | 1 | 1 |
| 4 | RUS | 37 | stop | PIT_MEDIUM | STAY | +0.39 | +0.20 |  |  | 1 | 1 |
# 2026 most-criticised pit calls: selection rule (fixed 2026-11-22)

Written before the search and before any PACE run on 2026 rounds 12 onward (sealed, D-71).
The list is chosen from press coverage only; PACE grades and the author's blind labels come after.
All ten results are published whatever PACE says.

## What counts
- A team's in-race pit call in a dry race of 2026: when to stop, which tyre, stopping or staying
  out under a safety car, VSC or red flag, and double-stack choices.
- Out: execution (slow stops, unsafe releases, penalties), wet or crossover calls (PACE does not
  judge wet races), stops forced by damage or a puncture, team orders, and plans set before the race.

## Evidence
- Post-race coverage published within 7 days of the race by an established outlet
  (Formula1.com, The Race, Motorsport.com, Autosport, RacingNews365, PlanetF1, BBC, Sky Sports,
  ESPN, The Guardian, Reuters, AP, or similar), or a quote from the team or driver. No forums or social posts.
- Only pages actually opened count; a search snippet does not.
- A page counts only if its criticism targets the in-race call itself. Criticism of the starting tyre,
  the race plan or the tyre allocation does not count, and neither does an admission about them.
  (Clarified 2026-11-22 at the author's request, before any PACE run on these calls.)

## Ranking
- Score = number of distinct outlets whose piece calls the decision wrong or costly,
  plus 2 if the team or driver publicly says it was the wrong call.
- Ties: the larger loss claimed in the coverage, in points (claimed finish against actual finish),
  then the earlier round. (Points rather than places: clarified 2026-11-22, before any PACE run.)
- Top 10 by score. Rounds after 22 Nov (Qatar, Abu Dhabi) are added under the same rule.
- The list is committed before the sealed rounds are opened and before the author labels it.

## Candidates
Kept in `docs/top10_2026_candidates.md`: round, driver, lap, the call, what critics said, sources.

## Frozen 2026-11-22
The author chose to run the ten now rather than wait for the last races, since they are shown as
representative cases. The list in `docs/top10_2026_candidates.md` is frozen as of this commit, covering
rounds 1–20; Las Vegas, Qatar and Abu Dhabi are not part of it. The author did not label the ten blind.

## How the ten are graded (fixed 2026-11-22, before any grade existed)
The author asked for these calls only, not a season review. Each call gets PACE's full evaluation at its fixed
lap (`docs/top10_2026_cases.json`): every model version and rival response, with no early stop, then the
confirmation on fresh simulated races if the loss is at least 1 point in every version.
- **Agrees:** grade best or fine. The reason is written from the simulator's numbers, at no API cost.
- **Disagrees:** PACE prefers another option and the grade is alternative or likely mistake.
- **Likely mistake:** confirmed loss of at least 1 point in every version, with evidence e >= 10 (the level one
  test needs at q = 0.1). This is not the paper's flag, which also needs the season-wide false-alarm check.
- **Not judged:** PACE abstains and states why. It is reported and is not counted as agreement.
- API cards are written only for calls where PACE disagrees, within a limit of $3.50.

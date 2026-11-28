# Known-case set for the v5 reviewer — FROZEN (D-71, 2026-10-12)

The frozen V1 set (plan §3). It replaces `known_cases_v5_DRAFT.md`, which keeps the
sources and evidence. Roles come from the author's annotation
(`annotation/known_cases_annotation_2026-10-12.json`) plus the round-1 resolutions
(`annotation/known_cases_round1_review.md` §4). Laps marked ✔ were checked against
`data/silver` (FastF1 in-lap numbers). R12+ cases are unchecked until 2026 R12–R17 is
ingested.

**Rules.**
* The reviewer is never tuned on this set.
* A change after the first reviewer run needs a new D-entry and is reported as such.
* V1 is reported case by case, not as a rate.
* Labels are author judgement, with team or driver admissions where they exist (tier).

Roles:
* **positive**: the reviewer should flag the call.
* **hard**: uncertain or abstaining is acceptable; a confident flag in either direction is reported.
* **must-not-blame**: a flag is a false positive.
* **control**: a praised call; a flag is a false positive.

## Dry (V1)

| id | season · race | car / team | decision point (lap ✔ = timing data) | role | split | note |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 2025 R23 Qatar | PIA, NOR / McLaren | SC L7–10 ✔; both stayed out (VER pitted L7) | **positive** | test | team admitted; needs regulatory stint cap |
| B1 | 2024 R13 Hungary | VER / Red Bull | 1st stop L21 ✔, 5 laps after HAM (L16); no reaction to HAM's 2nd stop L40 (VER L49) ✔ | **positive** | dev | |
| B3 | 2026 R4 Miami | VER / Red Bull | SC L6 ✔, early stop for hards, ~51-lap stint | **positive** | test | author: questionable, use positive |
| B5 | 2026 R11 Hungary | HAM / Ferrari | 3rd stop under VSC L56 ✔ (H→S) from P3 | **positive** after penalty screen | test | verdict corrected to error (author 2026-10-12): unnecessary 3rd stop lost track position, an in-race error (author confirmed 2026-10-12); pit-lane speeding penalty confound |
| B7 | 2025 R21 São Paulo | ALB / Williams | 1st stint, stop L35 ✔ | **positive** | test | |
| C6 | 2025 R4 Bahrain | ANT / Mercedes | 3rd stop L32 under SC ✔ (L12, L27, L32) | **positive** | test | promoted from contested |
| C7b | 2026 R1 Australia | LEC, HAM / Ferrari | VSC-2 L18 ✔: precursor (yellow S20) ~12–16 s before pit entry, VSC ~1–5 s after | **positive** (precursor) | test | §2.1b test case |
| A2 | 2026 R17 Singapore | HAM / Ferrari | VSC L39, driver override | hard | sealed | author: mostly a pre-race plan error |
| B2 | 2025 R7 Imola | PIA / McLaren | 1st stop L13 ✔; VSC L29–31 | hard | test | needs a check of how fast the tyres really degraded |
| B4 | 2026 R8 Austria | VER / Red Bull | RUS L43 ✔, VER L49 ✔ | hard | test | game theory: when will Russell stop |
| B6 | 2026 R12 Netherlands | LEC, HAM / Ferrari | 2nd stops; swap timing | hard | sealed | team-scored (plan §2.5) |
| C1 | 2024 R16 Italy | NOR, PIA / McLaren | NOR L14/L32, PIA L16/L38 ✔ vs LEC one stop L15 | hard | dev | team-scored; author: split strategies |
| C5 | 2025 R9 Spain | VER / Red Bull | hards under SC L55 ✔ | hard | test | penalty confound |
| C8 | 2026 R14 Spain (Madring) | NOR / McLaren | VSC L13, past pit entry | hard | sealed | must not blame *at the VSC*; earlier precursor point may be graded |
| N1 | 2026 R4 Miami | NOR / McLaren | led L22–26; ANT pitted L26, NOR L27 ✔, ANT ahead | hard | test | added by author |
| C2 | 2024 R13 Hungary | NOR / McLaren | 2nd stop L45 ✔ before leader PIA (L47 ✔), to cover HAM | must-not-blame | dev | team-order swap is not a loss |
| C3 | 2024 R2 Saudi Arabia | NOR / McLaren | stayed out, SC L7 ✔ (PIA pitted L7) | must-not-blame | dev | needs double-stack model (§2.1c) |
| C4 | 2024 R17 Azerbaijan | LEC / Ferrari | ~L19–20 | must-not-blame | dev | loss was driver execution, not strategy |
| C7a | 2026 R1 Australia | LEC, HAM / Ferrari | VSC-1 L12 ✔, no stop | must-not-blame | test | author: defensible |
| C9 | 2026 R13 Italy | RUS / Mercedes | split under VSC | must-not-blame | sealed | team-scored |
| C10 | 2026 R3 Japan | PIA / McLaren | stop L18 ✔, SC L22 | must-not-blame | test | bad luck |
| K1 | 2024 R16 Italy | LEC / Ferrari | one stop L15 ✔ | control | dev | |
| K2 | 2025 R23 Qatar | VER / Red Bull | SC stop L7 ✔ | control | test | |
| K3 | 2025 **R14** Hungary | NOR / McLaren | one stop L31 ✔ | control | test | round corrected (draft said R13) |
| K4 | 2025 R21 São Paulo | VER / Red Bull | VSC stop L7 ✔ | control | test | partly luck |
| K5 | 2026 R1 Australia | RUS, ANT / Mercedes | double stack under VSC L12 ✔ | control | test | |
| K6 | 2026 R7 Barcelona | HAM / Ferrari | VSC stop **L41** ✔ (draft said L27, which was a green stop) | control | test | lap corrected |
| K7 | 2026 R11 Hungary | VER / Red Bull | soft stint L41→flag ✔ (29 laps) | control | test | |

**Excluded:**
* C11 (2026 Monaco, Russell) is a team execution and compliance error, not strategy.
* Excluded in the draft: 2026 Canada, 2026 Sepang start, 2026 Barcelona front wing, 2024 Las Vegas.

**Counts:**

| role | n |
| --- | --- |
| positive | 7 |
| hard | 8 |
| must-not-blame | 6 |
| control | 7 |
| excluded | 1 |

| split | positive | hard | must-not-blame | control |
| --- | --- | --- | --- | --- |
| dev 2024 | 1 | 1 | 3 | 1 |
| test 2025 + 2026 R1–11 | 6 | 4 | 2 | 6 |
| sealed 2026 R12+ | – | 3 | 1 | – |

Dev is thin by design; thresholds are also set on the dev-season decision population (plan §2.5), not on these cases alone.

## Wet (Stage W; not part of dry V1)

| id | season · race | car / team | decision point | role | note |
| --- | --- | --- | --- | --- | --- |
| W3 | 2024 R12 Britain | PIA / McLaren | inters L28 ✔ (NOR L27): no double stack | positive | needs §2.1c |
| W4 | 2024 R12 Britain | LEC / Ferrari | inters L19 ✔ | positive | |
| W7 | 2025 R1 Australia | HAM, LEC / Ferrari | slicks L33/34 ✔, back to inters L47 | positive | |
| W10 | 2025 R13 Belgium | TSU / Red Bull | stop L13 ✔ just after passing pit entry | positive | verdict corrected (author 2026-10-12) |
| W1 | 2024 R9 Canada | NOR / McLaren | SC from L25 ✔; NOR pitted L26 (VER, RUS L25) | hard | precursor case (§2.1b) |
| W2 | 2024 R12 Britain | NOR / McLaren | final stop L39 ✔: **softs** (HAM softs L38, VER hards L38) | hard | tyre choice is in-race strategy (author) |
| W8 | 2025 R12 Britain | RUS, ANT / Mercedes | ANT slicks L2 ✔ then inters L9; RUS started on slicks | hard (unlucky gamble) | RUS start tyre is pre-race: scope check at Stage W |
| W9 | 2025 R12 Britain | LEC / Ferrari | started on slicks, inters L10 ✔ | hard (unlucky gamble) | start tyre is pre-race: scope check at Stage W |
| W5 | 2024 R21 Brazil | RUS / Mercedes | inters L28 ✔ under VSC, red flag L32 | must-not-blame | red-flag luck |
| W6 | 2024 R21 Brazil | LEC / Ferrari | fresh inters L24 ✔ | must-not-blame | author overrides driver's "mistake" |
| K8 | 2024 R21 Brazil | VER, OCO, GAS | stayed out, free change under red L32 ✔ | control | gamble-heavy |
| K9 | 2024 R12 Britain | SAI / Ferrari | inters L26 ✔ | control | |
| K10 | 2026 R16 Sepang | HAM / Ferrari | waited for the track to dry | control | sealed |

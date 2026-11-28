# OpenF1 vs FastF1 cross-check audit

Generated: 2026-08-14T00:57:09  
Years audited: 2023, 2024, 2025, 2026  
Sessions compared: 103; comparison rows: 8335

Session matching: silver (year, round, R/S) mapped to OpenF1 session_key by year + session_name (Race/Sprint) + start time within 6 h.
`match` is null when one source has no data for that driver/check (e.g. the OpenF1 `/pit` endpoint has no data for 2023 sessions).

## Match rates per check

| check | compared | match | mismatch | null (no data) | match rate |
|---|---:|---:|---:|---:|---:|
| lap_count | 2081 | 1893 | 173 | 15 | 91.6% |
| pit_stops | 2084 | 1701 | 107 | 276 | 94.1% |
| stint_compounds | 2082 | 1989 | 78 | 15 | 96.2% |
| classified_position | 2088 | 2039 | 47 | 2 | 97.7% |

## Lap-count delta distribution (openf1 - fastf1)

| delta | n drivers |
|---:|---:|
| -24 | 9 |
| -23 | 9 |
| -22 | 1 |
| -1 | 15 |
| +0 | 1893 |
| +1 | 139 |

## Pit-stop-count delta distribution (openf1 - fastf1)

| delta | n drivers |
|---:|---:|
| -1 | 104 |
| +0 | 1701 |
| +1 | 2 |
| +2 | 1 |

## Per-year match rates

| year | check | compared (non-null) | match rate |
|---:|---|---:|---:|
| 2023 | classified_position | 558 | 96.4% |
| 2023 | lap_count | 555 | 88.8% |
| 2023 | pit_stops | 376 | 92.6% |
| 2023 | stint_compounds | 555 | 97.8% |
| 2024 | classified_position | 599 | 98.7% |
| 2024 | lap_count | 596 | 95.3% |
| 2024 | pit_stops | 536 | 95.1% |
| 2024 | stint_compounds | 596 | 98.8% |
| 2025 | classified_position | 599 | 98.0% |
| 2025 | lap_count | 594 | 91.9% |
| 2025 | pit_stops | 575 | 96.2% |
| 2025 | stint_compounds | 595 | 93.9% |
| 2026 | classified_position | 330 | 97.9% |
| 2026 | lap_count | 321 | 89.1% |
| 2026 | pit_stops | 321 | 90.3% |
| 2026 | stint_compounds | 321 | 92.8% |

## Worst offenders (sessions by mismatch count)

| year | round | session | mismatches |
|---:|---:|---|---:|
| 2025 | 6 | R | 20 |
| 2025 | 13 | R | 18 |
| 2026 | 1 | R | 17 |
| 2026 | 2 | S | 16 |
| 2026 | 11 | R | 15 |
| 2026 | 7 | R | 14 |
| 2023 | 12 | S | 13 |
| 2025 | 6 | S | 12 |
| 2023 | 19 | R | 11 |
| 2023 | 14 | R | 11 |
| 2023 | 16 | R | 11 |
| 2025 | 23 | S | 10 |
| 2023 | 18 | R | 8 |
| 2023 | 3 | R | 8 |
| 2025 | 23 | R | 8 |

### Sample mismatches (up to 5 per check)

| year | round | session | driver | check | fastf1 | openf1 |
|---:|---:|---|---:|---|---|---|
| 2023 | 1 | R | 31 | lap_count | 41 | 42 |
| 2023 | 1 | R | 81 | lap_count | 13 | 14 |
| 2023 | 2 | R | 11 | lap_count | 50 | 51 |
| 2023 | 2 | R | 23 | lap_count | 27 | 28 |
| 2023 | 3 | R | 1 | lap_count | 58 | 59 |
| 2023 | 8 | R | 63 | pit_stops | 2 | 1 |
| 2023 | 10 | R | 10 | pit_stops | 2 | 1 |
| 2023 | 10 | R | 31 | pit_stops | 1 | 0 |
| 2023 | 11 | R | 2 | pit_stops | 3 | 2 |
| 2023 | 11 | R | 10 | pit_stops | 1 | 0 |
| 2023 | 8 | R | 22 | stint_compounds | MEDIUM|HARD|UNKNOWN | MEDIUM|HARD|HARD |
| 2023 | 12 | S | 3 | stint_compounds | WET | WET|INTERMEDIATE |
| 2023 | 12 | S | 10 | stint_compounds | INTERMEDIATE | WET|INTERMEDIATE |
| 2023 | 12 | S | 11 | stint_compounds | WET | WET|INTERMEDIATE |
| 2023 | 12 | S | 16 | stint_compounds | WET|INTERMEDIATE | WET|INTERMEDIATE|INTERMEDIATE |
| 2023 | 3 | R | 2 | classified_position | 16 | R |
| 2023 | 3 | R | 10 | classified_position | 13 | R |
| 2023 | 3 | R | 20 | classified_position | 17 | R |
| 2023 | 3 | R | 21 | classified_position | 15 | R |
| 2023 | 3 | R | 31 | classified_position | 14 | R |

## Sessions that could not be matched to an OpenF1 session_key

All silver R/S sessions were matched and fetched.

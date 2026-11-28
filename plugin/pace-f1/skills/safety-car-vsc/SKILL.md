---
name: safety-car-vsc
description: How to judge calls around safety cars, virtual safety cars and yellow flags, and the value of staying out to catch a cheap stop. Use for flagged decision points, for any call at a high-neutralisation track, and when a yellow is visible.
---

# Safety car, VSC and yellows

## Why they matter

A stop under a safety car costs much less time than under green, and under a
VSC somewhat less. The shares the simulator uses are in
`simulate().method` (`stop_cost_under_sc_share_of_green`,
`stop_cost_under_vsc_share_of_green`); quote them from there.
So:

- staying out keeps the option of a cheap stop if a neutralisation comes;
- at tracks with many safety cars, running long is often part of the plan;
- when a safety car is out, cars whose stop is near usually take it.

## What to check

1. `circuit_card().neutralisations`: the safety-car rate against an average track,
   and whether random VSCs are simulated here. VSCs are simulated only at
   tracks with many neutralisations in earlier seasons, or once rain has fallen
   in the race. Elsewhere a VSC exists in the simulator only when declared.
2. For a flagged point (`simulate().verdict.episode` ends in `-flag`):
   - could the car still reach the pit entry when the flag came out?
     (`get_decision().state.flag.could_commit`)
   - how long had the flag been out? (`known_for_s`)
   - a VSC can end before the car reaches the pits. A team that says "box if it
     is still VSC" and then stays out made a reasonable call, not an error.
3. For a yellow (`state.incident`): the fact sheet gives the chance it becomes a
   SC or VSC within 3 minutes. Never predict whether a neutralisation will come
   from what happened later.

## How to explain a call

- If the team stayed out at a high-neutralisation track, say whether waiting for
  a cheap stop was part of the value, and that the simulator credits it
  (`simulate().method.reviewed_car_safety_car_stop`).
- If no safety car came, that is luck, not evidence the call was wrong.
- If the grade is a flag and the call was about a neutralisation, apply the
  `hidden-information-check` before writing.

---
name: tyre-offset
description: How to judge running a stint longer to get a tyre offset (fresher or softer tyres than the cars around later in the race), especially at tracks where passing is hard. Use when the team stayed out longer than the simulator preferred, or chose a different tyre from its rivals.
---

# Tyre offset and tyre differentiation

On a track where passing is hard, a car that runs at the same pace as the car
ahead will never pass it. Teams create a difference on purpose: they stay out
longer so their next stint is on fresher tyres than the cars around them, or
they pick a different compound. Later in the race that gap in tyre age turns
into a pace gap big enough to pass. Running long also gives clean air when the
cars ahead stop, and keeps the chance of a cheap stop if a safety car or VSC
comes.

## What the circuit card tells you

`circuit_card().passing.pace_needed_for_20pct_per_lap_s` is how much faster a
car must be, from 1 s behind, to have a 20% chance of passing on a lap. Roughly:
under 1.0 s is an easy track (Austin, Bahrain, Miami), about 1.4 s is hard
(Singapore, Hungary), 2 s or more is very hard (Monaco). On hard tracks:

- a small pace advantage is nearly worthless: the car stays stuck;
- an offset only pays when it is large enough to clear that threshold;
- track position after the stops matters more, which favours the undercut.

## How to explain a call

1. Estimate the tyre offset the team was building: the age difference to the
   cars it would race after both have stopped (`race_timeline` gives tyres and
   ages; `get_decision` gives the field around the car).
2. Compare that offset, turned into pace with the wear per lap from
   `simulate().view.wear_s_per_lap`, with the track's passing threshold.
3. Say whether the plan could plausibly work here, and whether the simulator's
   preferred earlier stop gives up that chance.
4. If the simulator still prefers stopping, the grade is usually "alternative":
   both plans are fair. Say so plainly.

## What the simulator does and does not model

- `simulate().method` lists what the simulator behind this verdict models:
  passing, wear, rivals' reactions, safety-car stops. Wear is smooth (no sudden
  tyre cliff); if the case hinges on a cliff or on something the method does not
  list, note it.

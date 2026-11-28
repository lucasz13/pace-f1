---
name: hidden-information-check
description: Before a flagged call (mistake or blunder) is finalised, look for things the timing data cannot show - damage, tyre or engine problems, team statements, a plan built around a safety car - and decide whether the expert must see the case. Post-race only.
---

# Hidden-information check

Teams decide with data we do not have: tyre temperatures and graining, damage,
power-unit problems, fuel and energy state, driver feedback, rival radio. A call
that looks poor on timing data can be right.

## When to run it

- Every flagged call (grade mistake or blunder, or `withheld` set).
- Any call where the research reports something the fact sheet does not show.

## What to look for in the research

1. Damage, a puncture, a failure or a problem reported at or before the lap.
2. Team or driver statements about tyre condition (graining, blistering,
   overheating) or about the plan ("we were waiting for a safety car",
   "we covered car X").
3. Radio that shows the call was forced ("box if it is still VSC" followed by the
   VSC ending before the pit entry).
4. Anything that contradicts the fact sheet (a different tyre, a different
   gap). A contradiction with the timing data is a data issue: say so.

## What to do

- If any of these could change the verdict, call `expert_note` with the
  reason and the source. Keep the grade as locked.
- If nothing is found, say "no hidden problem reported" in the card.
- Only use what was knowable to the team at the time to explain the call. The
  final result is never a reason.

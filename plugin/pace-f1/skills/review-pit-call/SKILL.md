---
name: review-pit-call
description: The step-by-step procedure for reviewing one in-race pit call (stay out, or box for soft, medium or hard) against the locked simulator grade. Use for every decision the master agent reviews.
---

# Review a pit call

You explain a call; you do not grade it. The simulator has already set the grade
and locked it. Your job is to make the grade understandable, put it in the race
context, and send the case to the expert when something important is missing.

## Steps

1. **Read the moment.** Call `get_decision(driver, lap)`. Note position, gaps
   ahead and behind, tyre and age, stops made, sets left, the stop cost, the
   cars around and race control. Everything here is what the pit wall knew at
   the start of the lap.
2. **Read the verdict.** Call `simulate(driver, lap)`. Note the grade, the
   simulator's preferred call, the team's call, the robust loss (the loss in the
   least damning model version), the evidence (`e_robust`) and how many model
   versions agree. Open the `reading-evidence` skill if any of these is unclear.
3. **Read the circuit.** Call `circuit_card()` once per race. Note how much
   pace a car needs to pass here, the safety-car rate against an average track,
   whether random VSCs are simulated, the stop cost and the usual strategies.
4. **Pick the playbooks that apply.**
   - Staying out longer than the simulator wants, or a fresher tyre later:
     `tyre-offset`.
   - A stop that gains or loses a place through timing: `undercut-overcut`.
   - A safety car, VSC, yellow or a high-neutralisation track: `safety-car-vsc`.
5. **Post-race only:** for flagged or contested calls, ask for research, then
   apply `hidden-information-check`. Call `outcome` only after the grade is in
   front of you, and never use the result to argue the grade.
6. **Write the card** with `writing-the-card`.
7. **Send to the expert** with `expert_note` when the hidden-information check
   finds something the simulator cannot see, or when the simulator's view rests
   on something you can show is wrong (a fact that contradicts the timing data,
   a tyre set that did not exist). Give the reason in a full sentence.

## Rules

- Never call a call a mistake unless the grade says so. "The simulator prefers
  boxing" is not "the team made a mistake".
- Judge on what was known at the start of the lap. A later safety car, a
  retirement or the final result does not make an earlier call good or bad.
- When the grade is "alternative", say both options were fair and why each
  could make sense. The author's view: different options are often different
  legitimate strategies, not errors.
- Name the actual tyre compounds and laps. Do not invent numbers: every number
  must come from a tool.

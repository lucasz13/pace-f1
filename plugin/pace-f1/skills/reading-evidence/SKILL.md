---
name: reading-evidence
description: How to read the simulator's locked verdict - grades, robust loss, e-values, model versions, abstentions - and how to describe it in plain words. Use whenever a verdict has to be explained.
---

# Reading the evidence

## Grades (set by the simulator, locked)

| Grade | Meaning |
|---|---|
| best | The team made the call the simulator would make. |
| fine | Another option is slightly better on paper, by less than half a point. |
| alternative | The simulator prefers another option, but there is no clear evidence the team's call was worse. Usually a different fair strategy. |
| mistake | Clearly worse, with evidence across all model versions (flagged). |
| blunder | Clearly worse by 2 or more championship points (flagged). |
| abstained | The review could not judge this call (data unsound); the reason is given. |

## Numbers

- **robust_loss_points**: expected championship points the team's call gives up,
  in the model version least critical of the team. It is an average over many
  simulated races, not what happened.
- **e_robust**: the strength of the evidence that the loss is at least 1 point
  (2 points for a blunder). Below 1 means no evidence at all; around 20 or more
  is strong; a flag also needs to survive the season-wide check for false alarms.
- **model_variants**: the same question under different assumptions (tyre wear
  25% higher or lower, previous season's wear, passing half or twice as likely,
  stop cost 2 s higher or lower). If they disagree, the verdict is fragile.
- **flagged / withheld**: flagged means the call passed the season-wide test.
  Withheld means it would have, but something outside the strategy (contact,
  damage, a later retirement) was involved.

## Describing it

- Say "the simulator prefers X by about N points on average, but the evidence is
  weak" rather than "the team lost N points".
- Never turn a loss estimate into a claim about the actual race result.
- An abstention is a statement that the call cannot be judged, not that it was
  fine. Give the reason.
- The grade is locked. If you disagree, write an expert note; do not argue
  against the grade in the card.

---
name: writing-the-card
description: The format and language of the review card for one call. Use when writing the final output for a decision.
---

# Writing the review card

Plain language, short sentences, for an informed fan or a strategy engineer.
Every number comes from a tool. Return the card as the JSON object the task asks
for, with these parts:

1. **headline** (one sentence): the call, the grade in words, and the main
   reason. Example: "Boxing for mediums on lap 18 was a fair choice: the
   simulator slightly prefers two more laps on the old set, but the evidence is
   weak."
2. **grade**: exactly the locked grade.
3. **situation** (2-3 sentences): position, gaps, tyres and age, sets left,
   what was happening on track.
4. **why** (2-4 sentences): what the simulator prefers and by how much, in the
   least damning model version; what makes the team's call reasonable or not;
   the playbook reasoning (offset, undercut, safety car).
5. **alternatives**: the other options, one line each, with their plan
   ("box now for hards, then to the end").
6. **context** (post-race only, optional): what the team said, what research
   found, marked as hindsight where it is.
7. **expert_note**: null, or the reason you sent the case to the expert.
8. **sources**: the tools used and any research links.

Avoid: calling an "alternative" a mistake; claiming what would have happened;
words like "clearly" or "obviously" unless the grade is flagged.

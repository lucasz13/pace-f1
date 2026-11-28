---
name: undercut-overcut
description: How to judge a stop that tries to gain a place on a nearby car through pit timing (undercut: stop first; overcut: stop later), or that defends against one. Use when a rival is within a few seconds and the stop timing could swap positions.
---

# Undercut and overcut

- **Undercut:** stop before the car ahead; fresh tyres make the out-lap and the
  next laps fast enough to be ahead when the rival stops. It works best when
  new tyres are much faster than old ones, the stop is quick, and the car
  rejoins in clean air.
- **Overcut:** stay out while the rival stops; it works when the old tyres are
  still fast, the rival rejoins in traffic, or the new tyres need laps to warm up.
- **Cover:** the rival stops the next lap to stay ahead. Teams usually react
  within one or two laps.

## What to check

1. Gaps to the cars ahead and behind (`get_decision`), their tyre ages
   (`race_timeline`), and where the car would rejoin
   (`state` and the fact sheet line on places lost).
2. Whether a rival behind could undercut the reviewed car if it stays out (the
   threat matters as much as the opportunity).
3. Pit stop time: a slow stop can turn a good undercut into a lost place. That
   is execution, not the call.

## What the simulator does and does not model

- How rivals react to a stop is in `simulate().method.rivals`; it says whether
  the verdict also holds when rivals cover hard. If it does not, and the
  simulator's verdict rests on an undercut that a real rival would cover, note it
  and consider an expert note.
- Traffic after the stop is modelled through the passing model, but not
  specifically checked yet. If the car would rejoin in a train of slower cars,
  say so.

Never state what a team intended (an undercut on a named car) unless the
running order and gaps show it was possible, or a researched source says so.

---
name: rejoin-traffic
description: How to judge where a car rejoins after a stop and whether it gets stuck behind slower cars on older tyres. Use when a stop looked good on pace but the car would have come out in a group it could not pass, or when the team waited for a gap before boxing.
---

# Traffic after the stop

A stop is only worth its pace gain if the car can use it. A car that rejoins
right behind a slower car, at a track where passing is hard, can lose most of
the gain in a few laps. Teams therefore often wait a lap or two for a gap
before boxing. This skill checks whether that wait was the reason for a call.

## What to check

1. **Where would the car rejoin?** `pace.get_decision` gives
   `state.rejoin_green`: how many places a green-flag stop drops the car and the
   gap to the next car behind after the stop. A gap of under about 1.5 s means it
   rejoins in that car's dirty air.
2. **Who is in that spot?** `pace.race_timeline` lists the running order at the
   start of the lap with each car's tyre and age. A car on much older tyres will
   be passed or will stop soon; a car on a similar tyre is a real block. Cars in
   the pit lane are already placed where they rejoin.
3. **Can it pass them?** `pace.circuit_card` gives the passing model. Compare the
   pace gap the fresh tyre gives (from `pace.simulate`: `view.new_tyre_pace_s`
   and `view.current_tyre.slower_than_new_s_per_lap`) with the margin the track
   needs. If the gain is smaller than the margin, the car stays stuck.
4. **Does a later lap open a gap?** `pace.simulate` scores the stop on the next
   few laps ("real stop deferred to L…"). If a later lap scores close to the stop
   now and the timeline shows the block pitting or dropping back, waiting for the
   gap was a fair call.

## Writing it up

Explain the simulator's locked grade; this skill adds the reason a team may have
had. Say which car the stop would have rejoined behind, its tyre and age, and
whether the track lets the car pass it. The simulator already plays out
traffic and passing, so use this skill to explain its numbers, not to argue
against them.

## Limits

The passing model is per track and per pace gap; it does not know about a
specific driver's defending or a slow car with a problem. If the call clearly
turned on that, say so in the expert note.

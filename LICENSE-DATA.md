# Data licence

The **code** in this repository is under the MIT licence (`LICENSE`).

The **data this project publishes** is under the Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 International licence (CC BY-NC-SA 4.0):
<https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode>. This covers:

- the decision cases and their locked grades (`artifacts/review/<year>/verdicts.jsonl`
  and the Hugging Face dataset built from them);
- the eval sets and expert labels (`data/eval/`);
- the review cards, agent cards and decision explorer data (`site/data/`);
- skill-pack eval cases shipped in this repository.

You may share and adapt this data for non-commercial purposes. You must credit it
as below, and you must share what you build from it under the same licence.

Credit it as: Zelong Liu, *PACE-F1: an open harness for reviewing in-race Formula 1
strategy calls* (2026), with a link to this repository.

## Sources

The published data is derived from public Formula 1 timing information obtained
through [FastF1](https://github.com/theOehrly/Fast-F1) and
[OpenF1](https://openf1.org), and from Pirelli's published tyre allocations. The
non-commercial, share-alike terms follow OpenF1's licence. Raw timing and telemetry
are **not** redistributed. The scripts in `scripts/` rebuild them from those
sources, under those sources' own terms.

This project is unofficial and is not associated in any way with the Formula 1
companies. F1, FORMULA ONE, FORMULA 1, FIA FORMULA ONE WORLD CHAMPIONSHIP, GRAND
PRIX and related marks are trade marks of Formula One Licensing B.V.

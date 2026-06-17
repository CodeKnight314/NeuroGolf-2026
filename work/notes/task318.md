# task 318 — derive log (2026-06-11)

## Rule (verified 267/267)
9x4: top 4 rows marks in 1, bottom 4 rows (below 4s divider) marks in 2.
output = 3 where EITHER half is marked (OR). NOTE: the old dossier trick
description said "both nonzero" (AND) — wrong; always re-verify.

## New net (385, 19.05 pts, +0.65 vs 737) — opset 14, 4 ops + Pad
Beats peer floor 430. 33 params, 352 B. task347/026 panel-combinator form:
Slice ch1-top + ch2-bottom (one-hot planes already binary), Max = OR,
Equal vs [0,...,1@ch3] grid-exact palette-0, Pad.

Build: scratch_task318_or.py (repo root).

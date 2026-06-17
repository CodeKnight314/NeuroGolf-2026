# task251 — fill box interiors with 1 (cost 78329 -> 10199, +2.04)

Rule: fill 4-conn enclosed zeros with 1; walls color 2 (closed rect boxes
plus distractor lines/crosses), grids 8x8..12x12, colors {0,1,2} only.

Direct reuse of the task002 visibility-seeded flood at 12x12: after seeding
all zeros with a straight wall-free line to the boundary (4 directional
running-max MaxPools), residual flood depth is 1 (data max — interiors are
convex rects) -> 4 steps = 4x margin @ 576B/step. Finish
V = 100 - 98w - z*(99+s), Pad(value=100), Equal palette.

Params 47, memory 10152. Replaced an 11-stage MaxPool dilation cascade
(78K). See findings: "Visibility-seeded flood fill". Second deployment of
the pattern same day it was invented (002).

## r196 — LEVER-M value-based demote (+0.106, banked)
cost 10199 → 9173. `/tmp/vdemote.py 251 10199`: all 26 f16 intermediates always integer in [0,255] →
demoted to u8 (0 kept f16); clean cut (≤4 islands), non-WALL. Pure dtype, byte-exact 266/266, KEPT.

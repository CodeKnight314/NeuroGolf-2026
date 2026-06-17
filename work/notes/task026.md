# task 026 — derive log (2026-06-11)

## Rule (verified 268/268)
5x7, halves cols 0-2 / 4-6 (divider col3 = 1s), cells in {0,9}.
output = 8 iff BOTH halves are 0 at the cell (NOR).

## New net (363, 19.11 pts, +0.69 vs 724) — opset 14, 4 ops + Pad
Beats peer floor 510. 33 params, 330 B. Same minimal panel-combinator form
as task347: ch0 one-hot planes ARE the zero-masks, so NOR(left,right) =
Mul(Slice ch0-left, Slice ch0-right). Equal vs [0,...,1@ch8] (grid-exact
palette-0), Pad. No Cast/Greater/Conv anywhere.

Build: scratch_task026_nor.py (repo root).

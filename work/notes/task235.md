# task 235 — derive log (2026-06-11)

## Rule (verified 69/69)
4x14 grid = three 4x4 panels of 5s (cols 0/5/10). Exactly 4 patterns occur,
bijective to colors: solid->2, hollow box->8, side-notches->3, bottom-notch->4.
Output row i = panel i's color repeated 3x.

## What was there before (1230, blend-biohack44, 17.89 pts)
Three parallel Slice+MatMul pipelines vs stored templates; Less/Not/And
cascade; 26 nodes.

## New net (262, 19.43 pts, +1.55) — CLASSIFY-TO-VALUE CONV, opset 14
Less than HALF the peer floor (572). 88 params, 174 B, 6 nodes:
1. The 4 patterns are already separable in a 3x2 window (rows 0-2, cols 0-1).
   Solve INTEGER weights so the window sum EQUALS the class color:
   ch5 kernel [[9,0],[-1,-4],[0,-2]] (solve A w = colors; A = pattern bits).
2. One Conv on the FREE `input`, strides [28,5]: stride-28 rows kill every
   vertical position except row 0, stride-5 cols hit each panel -> (1,1,1,6),
   24 B. s[panel] = color, directly.
3. Slice 3 cols, Reshape row->column (1,1,3,1), broadcast-Add zeros(1,1,1,3)
   -> (1,1,3,3), Equal(palette [99,99,2,3,4,99,99,99,8,99]) -> bool, Pad.

## Generalizable trick (added to findings)
Template-classification tasks: don't match templates — find a small window
where classes differ and SOLVE integer kernel weights mapping window bits
straight to the output color (A w = c, underdetermined, integer solutions
abound). Strided conv on free input reads all panels at once. Works whenever
panel positions are fixed and classes are linearly separable by one
functional, which binary patterns always are.

Build: scratch_task235_panels.py (repo root).

## r173 WIN — general u8-conversion sweep: 262 -> 223 (+gain, claude-derive). 266/266 exact.
`/tmp/u8_convert.py 235` -> dtype-only replica: value/mask/coord planes (range_probe u8-safe, non-neg int <=255) cast to u8, float-only locks (MatMul/Einsum/ReduceSum/Conv/Div/Mod/TopK) kept float, boundary Casts auto-inserted, dual-role consts split. Found by the full u8_convert sweep (scan_dtype heuristic had missed it).

## tick83 NOTE (no fold) — claude-derive
Tail `Add(t7, i8_u8=[0,0,0] shape(1,1,1,3)) → t9` is NOT an offset — it's a BROADCAST-TILE: t7 is a
column (1,1,3,1), adding a (1,1,1,3) zero tensor broadcasts to (1,1,3,3), replicating the column across
3 cols. Looks like a foldable +0 but it does real work; cannot drop. Net already tiny (223, pts 19.6).

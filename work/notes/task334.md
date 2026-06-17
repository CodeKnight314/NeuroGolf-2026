# task 334 — derive log (2026-06-11)

## Rule (verified 271/271)
5x5 marks in ONE color c in {1,2,3}; output = fixed 3x3 row+col pattern of 5s
per color (1->plus@(1,1), 2->T@(0,1), 3->L@(2,2)). The mark POSITIONS are
noise — pure LUT on the color. (Old net thresholded row/col sums: 572.)

## New net (226, 19.58 pts, +0.93) — PRESENCE-SELECTED CONVTRANSPOSE, opset 14
Beats peer floor 277. 48 params, 178 B, 4 ops + Pad:
1. pres = ReduceMax(`input`, axes=[2,3]) -> (1,10,1,1) per-channel presence
   (free global stats, 40 B).
2. Slice ch1:4 -> (1,3,1,1) one-hot of the color.
3. pat = ConvTranspose(p3, W (3,1,3,3) = the three patterns as kernels):
   the presence one-hot SELECTS its pattern straight into (1,1,3,3) —
   no Reshape/MatMul/Gather.
4. Equal([0,...,1@ch5,...]) grid-exact palette-0 -> bool; Pad -> output.

## Generalizable trick (added to findings)
Color/class -> fixed-pattern LUT = ConvTranspose(one-hot (1,k,1,1),
W (k,1,H,W) of stored patterns): selection and spatial expansion in ONE op.
Works for any "which class is present -> emit template" task; presence
one-hot from free ReduceMax + channel Slice.

Build: scratch_task334_lut.py (repo root).

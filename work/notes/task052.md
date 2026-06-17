# task 052 — derive log (2026-06-11)

## Rule (verified 267/267 in numpy BEFORE building)
3x3 grids, no color 0 in inputs. A row whose 3 cells share one color maps to
[5,5,5]; every other row maps to [0,0,0].

## What was there before (1228, peers floor 562, 17.89 pts)
ReduceSum per-color counts; ReduceMax row maximum; Equal winning color; Mul/
Where broadcast of 5s.

## New net (501, 18.78 pts, +0.90) — CAUCHY-SCHWARZ UNIFORMITY, opset 14
Beats the peer floor (562). 84 params, 417 B memory, 9 nodes:
1. **Uniformity without per-color counting**: for 3 values,
   3*(a^2+b^2+c^2) == (a+b+c)^2 iff a==b==c (Cauchy-Schwarz equality).
   Exact in fp32 (values <= 9, sums <= 729).
2. **Strided Conv straight off `input` (free tensor)**: kernel (1,10,1,3) of
   palette weights with strides=[1,28] — only column 0 fits, so the output is
   already (1,1,30,1) = per-row sum(v) at 120 B. A second conv with 3*pal^2
   weights gives 3*sum(v^2). No 10-channel crop ever materializes (a
   (1,10,3,3) Slice alone would cost 360 B).
3. Slice rows 0:3 (shared start/end/axes inits), sq = Mul(s1,s1),
   iseq = Equal(s2, sq) -> bool (3 B).
4. vals = Cast(iseq)+ones(1,1,1,3) in {1,2}; Equal(vals, palette
   [1,...,2@ch5,...,99]) -> (1,10,3,3) bool; Pad -> `output` (free).

## Generalizable trick (added to findings)
Row/column uniformity = power-sum identity, NOT per-color counting: two
palette-weighted strided Convs on `input` + Mul + Equal. Kills the whole
one-hot crop. Works for any "uniform line/region" predicate; n*sum(v^2) ==
(sum v)^2 generalizes to any region size n.

Build: scratch_task052_uniform.py (repo root).

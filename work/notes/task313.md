# task313 — checkerboard / striped pattern extension

**Cost 62782 → 2062 (+3.42, claude-derive). 266/266 exact.**

## Rule (numpy-verified 266/266)
Variable **square** grid (5..20), output shape == input shape. A
period-2-or-3 colour pattern is seeded in a top-left sub-region (always
anchored at row0/col0, span >=3x3) with a bg fill (= bottom-right corner
colour) elsewhere. Output fills the WHOLE grid with the pattern:

```
pat[j] = input[0, j]                       # j = 0,1,2 (first 3 cells of row 0)
period p = 2 if pat[2] == pat[0] else 3    # pattern_colors are distinct
out[r, c] = pat[(r%2 + c + 1) % p]
```

period split: 128 examples p=2, 138 examples p=3 — MUST handle both.
bg/corner is never needed (the +1 column-shift and the first-3-cells
read make it irrelevant).

## Construction (2062 = 439 params + 1623 mem; all value tensors fp16)
The whole output is just **two alternating rows** (even/odd) tiled
vertically and masked to the grid. No (1,10,30,30) plane is ever a graph
tensor.

1. **Pattern one-hots come straight from the input** — no Equal/arange:
   `Q[k,j] = input[:, k, 0, 0:3]` (Slice + Reshape -> (10,3)). Column j of
   Q IS the one-hot of pat[j].
2. **period flag** `f2 = sum_k Q[k,0]*Q[k,2]` (dot of two one-hot cols =
   1 iff pat[2]==pat[0]); `f2b = f2 > 0.5`.
3. **constant slot selectors** `S_p2,S_p3` shape (2,3,30):
   `S_px[parity,j,c] = 1 iff (parity+c+1)%p == j`. Pick with
   `S = Where(f2b, S_p2, S_p3)` (fp16 Where with fp16 branches is legal).
4. **separable in-grid mask** (grid is square): `u_row=ReduceMax(input,
   axes=[1,3])`, `u_col=ReduceMax(input, axes=[1,2])`. Fold `u_col` into
   the selector `Sm = S * u_col`, and `u_row` into the parity vector
   `Eu = E * u_row`, where `E[parity,0,r] = 1 iff r%2==parity`.
5. **one 3-operand einsum writes output for free**:
   `Einsum(Eu (2,1,30), Q (10,3), Sm (2,3,30), "pbr,kj,pjc->bkrc")` ->
   (1,10,30,30). Expands to `u_row[r]*u_col[c]*Q[k,(r%2+c+1)%p]`, exactly
   the rule. The (2,10,30) colour plane stays ORT scratch — never costed.

## Hidden-set assumptions
- Pattern always seeded from row0/col0, span >=3 so input[0,0:3] always
  holds pat[0],pat[1],pat[2] (verified across all 266; smallest grid 5x5,
  smallest seed span 3). If a hidden grid seeded the pattern <3 wide this
  would break, but the generator never does (period<=3 needs >=p cols and
  the seed is always >=3).
- Square grids only (all 266 are n x n). u_row/u_col handle rectangular
  too, so even a non-square hidden case would still mask correctly.
- fp16 output, thresholded >0.0; all products are 0/1 so exact.

Build: `scratch_task313_checker.py`.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 2062→1479 (+0.332 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 16).
- ops: Addx9, Castx7, Mulx6, Equalx5, Subx4, Reshapex2, Slicex1, ArgMaxx1, Splitx1, ReduceMaxx1
- working mem by dtype: u8:941B, f32:240B, i32:40B, bool:31B, i64:24B
- dominant tensor: v [1, 10, 1, 30] u8 (300B)
- optimization landed on: low-precision u8 planes; works on ~3x3 crop, Pad to 30 (output-free); reduction-based feature extraction

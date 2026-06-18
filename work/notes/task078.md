# task078 — colour-2 cells stack below the 1-shape (anti-gravity)

**DONE: 11496 → 4140 (+1.02, claude-derive, r77-pending). 266/266 exact.**
Build `scratch_task078_stack.py`. Fixed 10×10, palette {0,1,2}. (Phantom-dry.)

## r-tick u8-BAND WIN — 3842 → 3240 (+0.1704) [claude-derive] `scratch_task078_u8band.py`
Old build used signed `rank = iotaR - low1` (low1 = lowest-1 row, or -1 sentinel) + (rank≥1 & rank≤n2)
— the subtraction + -1 sentinel forced f16 on the whole row-rank web (rank = 200B [10,10] plane).
REWROTE the band test as direct UNSIGNED comparisons: with `low1' = low1+1` (shift → non-negative;
marker cols = maxr+1, no-1 cols = 0), the band {iotaR : low1' ≤ iotaR < low1'+n2} is EXACTLY the
original (incl the no-1 case [0,n2) — no sentinel behavior change, hidden-safe). new2 =
GreaterOrEqual(iotaR,low1') & Less(iotaR, low1'+n2). No subtraction, no negatives, no -1 sentinel.
Eliminates the 200B signed `rank` plane and lets the value/mask web go u8: Ve→u8, ones/twos Equal(u8),
onesf/rowterm/maxr/colhas1/low1'/hi all u8 (u8 ReduceMax OK). twosf stays f16 (feeds ReduceSum, no u8
kernel). 266/266 exact. LEVER (findings tick95-vein): a signed `iota - pos` rank+threshold band is an
unsigned `iota ≥ pos' & iota < pos'+len` window after a +1 shift — kills the signed plane, unlocks u8.

## Rule (numpy-verified 266/266)
Per column independently: the colour-2 cells rise and **stack contiguously just
below the lowest colour-1 cell** in that column (as if anti-gravity pulls them up
into the underside of the 1-shape). The 1-shape is unchanged; the 2-count per
column is preserved. (If a column has no 1, the 2s stack from the top, row 0.)

## ONNX construction (per-column placement, no iteration)
- Einsum-crop V plane (colour) to 10×10.
- `low1[c]` = lowest row with a 1 in column c, else −1:
  `maxr = ReduceMax(iota_r · ones, axis=0)`; `low1 = Where(col_has_1, maxr, -1)`.
- `n2[c] = ReduceSum(twos, axis=0)` (count of 2s per column).
- new-2 mask: `rank = iota_r − low1` (broadcast (N,1)−(1,N) → (N,N)); a cell is a
  new 2 iff `1 <= rank <= n2[c]` (`GreaterOrEqual(rank,1) & LessOrEqual(rank,n2)`).
  This places exactly n2 contiguous 2s starting one below low1.
- compose `Where(ones, 1, Where(new2, 2, 0))`, re-one-hot, Pad 10→30.
- Very cheap (4140) — pure per-column arithmetic on one 10×10 plane, no Gather/
  Scatter/CumSum.

## Hidden-set assumptions
- Always 10×10, palette {0,1,2}; 2s always fit below the lowest 1 within the grid;
  per-column independent (no horizontal interaction). All verified across 266.

## Reusable trick (added to findings.md)
COLUMN-STACK / ANTI-GRAVITY without iteration: place K items contiguously from an
anchor row A downward via a RANK plane `rank = iota_r − A` and the band test
`1 <= rank <= K`. A and K are per-column vectors (ReduceMax / ReduceSum over rows),
broadcast against iota_r. No Scatter, no loop, no CumSum.

Build: `scratch_task078_stack.py`.

## r166 WIN — u8 VALUE-TAIL (4140 -> 3842, +0.075, claude-derive). 266/266 exact.
The value plane is a clean 3-tensor tail: two_or_0=Where(new2,c2,c0)∈{0,2}; outV=Where(ones,c1,
two_or_0)∈{0,1,2}; outV4=Reshape(outV); oh=Equal(outV4,pal); output=Pad(oh). All int [0,2] -> u8.
The NEGATIVE rank chain (rank=iota_r−low1 ∈[−4,10], low1∈[−1,4]) feeds ONLY bool masks (ge1/len2/
new2 via GE/LE) -> NOT on the value path -> left f16, NO ramp-shift needed. Einsum (Ve, input-
coupling f32) + ReduceMax/ReduceSum all on the mask/index side. `scratch_task78_u8tail.py`: retype
two_or_0/outV/outV4 -> u8; SPLIT dual-use c1/c2 (Equal(V,·) f16 + Where u8 -> add c1_u8/c2_u8);
c0->c0_u8, pal->pal_u8 (single-use, drop originals). Where(bool,u8,u8)/Equal(u8,u8)/bool-Pad all OK.
Save 300B. Hidden-safe (dtype-only replica). FOOTGUN: work/best uses task078.onnx (zero-padded).

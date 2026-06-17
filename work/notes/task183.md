# task183 — quadrant corner recolor (cost 6059, was 24854, +1.41)

Rule: square grid (6/8/10), 1-walls at rows/cols 1 and H-2, corners hold 4
colors (never 0/1/8), inner (H-4)^2 region holds an 8-pattern. Output = inner
size; each 8 takes the color of its quadrant's corner; 0 stays 0. 266/266.

Construction (fp16 tail, params 121, memory 5938):
- Dynamic corner reads: edgecol = MatMul(input, onehot(H-1) col vector) gives
  the last COLUMN of every channel (1,10,30,1); BR = MatMul(rowlast^T, edgecol),
  TR = its row 0; BL/TL from the static col-0 slice. Corner vectors stay
  one-hot (1,10,1,1) — no palette needed downstream.
- Color field: cf = Where(qcol, Where(qrow, TL, BL), Where(qrow, TR, BR)) on
  (1,10,6,*) f16 — nested Where with broadcast half-masks (Less(iota6, (H-4)/2)).
- mask8 = Slice(input, ch8, 2:8, 2:8) (1,1,6,6) — corners are never 8 so the
  slice is clean even where it overlaps the corner diagonal.
- out6 = Where(mask8, cf, ch0*regionmask) then Pad -> f16 output free.

Generalizes to any square size (no hardcoded {6,8,10}) for hidden-set safety
at +0.25pt cost vs a size-switch.

## u8 value-chain golf — 6050 → 4774 (gate +0.2369, claude-derive, r156 queue). 265/265.
`scratch_task183_u8.py`. SCANNER-FRESH MINING: this was an `agent`-built net nobody re-audited for u8.
LOCKS (stay f32): t33/t34 (1,10,30,1) MatMul corner-read operands 1200B each; the index chain
t24/t27/t28/t43/t44 + bool masks t45/t46/t51/t52/t53 — ALL off the value path. RECOVERS u8 (value
path, one-hot {0,1}): the four corner Casts t39/t40/t41/t42 already form an f16 dtype boundary
(Cast to=10) DOWNSTREAM of the f32 MatMuls -> flip to=2; the Where field t47/t48/t49, bg-fill
t55=Cast/t56=Mul(i10,t55), t57=Where -> Pad all inherit u8. i10 (1,10,1,1) channel mask {0,1}->u8;
output decl->u8. Bumped opset->14 (u8 Mul kernel). The 3x 720B (t57/t56/t49) one-hot planes halve.
Hidden-safe dtype-only rewrite of a byte-exact banked net.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 4774→2670 (+0.581 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 12).
- ops: Slicex6, Wherex5, Lessx4, ReduceSumx2, Subx2, Castx2, Mulx2, Divx1, Addx1, Expandx1
- working mem by dtype: f32:1048B, i64:720B, bool:456B, u8:360B
- dominant tensor: cidx [1, 10, 4, 2] i64 (640B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); reduction-based feature extraction

<!-- claude-derive 2026-06-16 -->
## fp16 demote (2026-06-16): via demote_v2.py
Mechanical f32→f16 demote with pinned-f32 island (couplers reading input + no-f16-kernel ops),
boundary casts auto-inserted; byte-exact under scorer DISABLE_ALL.

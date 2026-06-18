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

## tick59 (2026-06-17, claude-derive) 2478 -> 2122, +0.155 — OPSET-BUMP BOOL-PAD TAIL
Tail was Equal->bool one-hot oh_b(360) -> Cast u8 oh(360) -> Pad to 30x30 -> u8 output. The u8 cast
existed ONLY because opset-12 Pad is numeric-only. Bumped opset 12->14, Pad the BOOL one-hot oh_b
DIRECTLY -> BOOL output (pad const = False), dropped the u8 plane (-360). Note: opset 13+ moved
ReduceSum's `axes` from ATTR to INPUT — had to rewrite both ReduceSum nodes (axes int64 init,
keepdims stays attr) or the checker rejects them. 265/265 byte-identical.
VALUE-PLANE collapse does NOT apply (6x6 < 9x9 small-grid floor — padding a (1,1,30,30) sentinel
plane (900B) costs more than the 10-ch one-hot it replaces). cidx int64 (640B, biggest item) is
LOCKED by GatherND batch_dims=2 (needs the (1,10,4,2) channel-replicated index).
REUSABLE: for any opset<=13 net whose tail Casts a bool one-hot to numeric just to feed a numeric
Pad-to-30 then outputs, bump to 14 + Pad the bool directly to a BOOL output. Distinct from tick51
value-plane (that's for LARGE grids); this is the small-grid sibling. Watch the ReduceSum axes
attr->input migration on any opset bump.

## einsum-corner read — 2122 → 1483 (gate +0.3583, claude-derive). 265/265.
`scratch_task183_einsumcorner.py`. The GatherND corner-read's index `cidx [1,10,4,2]` int64 = 640B
(Expand of lmask*lastW across all 10 channels) was the single biggest tensor (~30% of cost).
REPLACED the whole GatherND chain (cidx_bc+cidx+cor_oh+cor_oh_to10+cor_w+cor = ~1032B) with ONE
selection-Einsum that folds row/col-select AND channel→color collapse:
  rowsel[2,30] = Cast(Equal(iota30[1,30], [0,lastW]^T[2,1]))   # onehot rows {0, W-1}, f32
  corners_val = Einsum('nchw,Rh,Cw,c->nRC', input, rowsel, rowsel, wvals[0..9]) -> [1,2,2] f32
  cor4 = Cast(Reshape(corners_val,[1,1,1,4]), f16)             # row-major = TL,TR,BL,BR (lmask order)
KEY LESSON: a strided Slice (start=[0,0],end=[W,W],step=[lastW,lastW]) ALSO grabs the 4 corners and is
~590B cheaper on paper, BUT its output shape is VALUE-dependent -> infer_shapes(strict) yields a
symbolic dim -> scorer returns "performance could not be measured" (and all-zero dummy W=0 -> negative
step crashes). GatherND/Einsum-with-static-index-shapes are static-inferable; dynamic-VALUE Slice/steps
are not. Prefer selection-vector Einsum for dynamic corner/edge reads — folding wvals into the same
Einsum gives the color values directly with NO big intermediate (corners_val is only 16B).

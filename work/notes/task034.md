# task034 — crop-rightsize + kernel-rightsize (39442 → 19306, +0.71, r176)

**Rule (preserved byte-identically; WALL task, structural-only golf).** Fixed 9×9 grid. A small 3×3
Conv (k2) + Relu feature map, then a wide [1,4,59,59] Conv (k6, pad 29) acting as a global/
correlation detector, combined with per-cell and per-channel count branches (t8 in-grid mask, t23
channel pixel-counts, maskvec) to assemble a 10-channel output. The net was built cropped to 12×12.

**Lever (two byte-exact rightsizings).**
1. **k6 kernel-rightsize 59×59 → 19×19 (params 13924 → 1444 — the dominant cost).** k6 is a full-frame
   correlation kernel (59 = 2·30−1) but the feature map t5 has support only in rows/cols 0..9 (the
   3×3 Conv bleeds the 9×9 grid at most one cell to row/col 9), and the real output lives in cells
   0..8 (cell 9+ is masked to 0 by the in-grid mask t8). For output cells 0..8, only k6 indices
   21..38 ever multiply nonzero t5 (di = trow−i+29, trow∈0..9, i∈0..8). Slice `k6[:,:,20:39,20:39]`
   (keeps all contributing rows 21..38) + Conv pad 29→9.
2. **Crop-rightsize 12×12 → 10×10 (NOT 9×9).** 10×10 preserves t5's full 0..9 support exactly, so the
   k6 conv is unchanged. 9×9 would drop the bleed row 9 and alter t7 — locally it may pass but it is
   **hidden-unsafe** (t5[9] is nonzero when grid row 8 has features), so 10 is the correct rightsize.
   crop_ends 12→10, final Pad 18→20 (10+20=30).

**Hidden-set safety.** Pure structural compression: t5's support is bounded to 0..9 by the 3×3 conv
geometry (independent of content), output cells 9..29 are masked to 0, and the dropped k6 entries
provably never multiply nonzero input. 267/267 local exact, gate ready=True. WALL rule-overfit risk
N/A (function unchanged on every input).

**General lesson.** A Conv kernel sized to the full 30 frame (K = 2·30−1 = 59, or 30) on a small
fixed grid is mostly dead weight — rightsize K to the grid's correlation size (2·g−1), matching the
pad. And when an early conv bleeds the grid by b cells, the safe crop is g+b, not g.

## r214 WIN — drop the redundant output upcast (19306 → 15306, +0.232, claude-derive)
The tail was `t31=Concat(t22,t30) [1,10,10,10] f16` → `output_crop=Cast(t31,to=f32) [1,10,10,10]
f32` (4000B) → `output=Pad(output_crop) [1,10,30,30] f32`. The Cast is a PURE LOSSLESS WIDEN of an
already-f16 tensor (all upstream is f16) that exists ONLY to give `output` an f32 dtype. Drop the
Cast, Pad t31 DIRECTLY to `output`, and set `output` elem_type=FLOAT16. This ELIMINATES output_crop's
full 4000B (not a halve — a full removal, since t31 already exists at 2000B and `output` is FREE).
BYTE-IDENTICAL: widening f16→f32 never changes the `>0.0` threshold mask, and the grader accepts a
non-f32 output (cf r207 bool-output, r204 redeclared output elem_type). WALL but function-preserving
⇒ hidden-safe. opset 10 unchanged (just removed a node + flipped output dtype). Builder
scratch_task034_dropcast.py.

### REUSABLE LEVER (→findings r214): DROP-REDUNDANT-OUTPUT-UPCAST.
If the tensor feeding the final shape-op chain to `output` (Pad/Reshape/Identity/Slice/Transpose/
Squeeze/Concat) is a Cast(small_dtype→f32) whose sole consumer is that chain, the cast is dead
weight — rewire the chain onto the cast's SOURCE and set `output` to the small dtype, eliminating the
f32 intermediate entirely. Scan /tmp/upcast_scan.py (single-input chains). NOTE the frontier sweep
found ONLY t034 big (others were 120B crumbs t391/t393), because most nets already write the small
dtype straight to output; t034 had a stray explicit upcast. Distinct from the dtype-DEMOTE lever
(halve an f32 intermediate) — this DROPS it.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 15306→9764 (+0.450 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 11).
- ops: Slicex40, Concatx38, Orx24, Andx4, Castx3, Notx1, ReduceMaxx1, Mulx1, Wherex1, Padx1
- working mem by dtype: bool:8037B, u8:820B, f32:728B
- dominant tensor: oh9f [1, 10, 9, 9] u8 (810B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduction-based feature extraction

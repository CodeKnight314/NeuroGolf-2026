# task240 — corner-motif symmetrize + dotted extensions (cost 24607 → 21358, +0.142 r190)
## r190 F16→U8 DEMOTE (lever L): 24607→21358, +0.142 BANKED. f16 body small ints → u8 (no Max
## even; pure dtype). Byte-identical (266/266 DISABLE_ALL). The earlier "AUDITED: skip" was about
## an ALGORITHMIC rebuild — the dtype demote is orthogonal and won. Tool /tmp/u8_demote.py. See lever (L).

RULE (mostly decoded, NOT fully verified): 19x19. Corner motif
replicates 4-fold symmetrically (out(r,c) = M(min(r,18-r),
min(c,18-c))); OFF-DIAGONAL marks additionally extend toward their
mirror with period 2 in their own color (row-wise if minr<minc, else
col-wise); diagonal marks only symmetrize; 63/266 examples have no
1-marks (extensions come from any off-diag color).

GOLF VERDICT (pre-r204): skip ALGORITHMIC rebuild. 4-flip Max symmetrize (4.3K) + min-coord plane
machinery + row/col value-carrying extension vectors ≈ 22K vs banked 24607 (+0.1). 19x19 planes
(722B f16) x ~20 ops floor it. — SUPERSEDED: the win was NOT the algorithm, it was the I/O framing
(see r204).

## r204 WIN — SCATTER ONE-HOT→VALUE COLLAPSE (lever A) + CROP-FRONT (lever N-EXT): 21358 → 6235, +1.2312 [claude-derive]
`scratch_task240_scatter_collapse.py` (surgical edit of work/best). 266/266 byte-identical, near
peer floor 5629. cost = params 13735 + mem 7623; the win was almost ALL params — the net scattered
a ONE-HOT, inflating both the scatter base and indices 10×.

THE STRUCTURE (banked): Slice(input)[:, :, 1:18:2, 1:18:2]→comp_onehot[1,10,9,9] f32 (strided to
the 9×9 odd-grid); Conv(color_w=[0..9])→value plane; Mul/ReduceMax×2 with src_masks/tgt_masks =
the symmetrize+extend machinery → comp_color_out[1,1,9,9] u8 (per-cell motif color); then
Equal([0..9])→[1,10,9,9] one-hot → reshape[810] → **ScatterND(base_bg[1,10,30,30] u8 = 9000
params, scatter_idx[810,4] = 3240 params, updates[810])** → output. The scatter places comp grid
(i,j) at output(1+2i, 1+2j) for ALL 10 channels (invariant verified for all 810 rows).

(A) SCATTER VALUE-COLLAPSE — scattering a one-hot into 10 channels is 10× wasteful. Scatter the
    VALUE instead, re-onehot at the very end:
      base_value[1,1,30,30] u8 = 0 on [0:19,0:19] (bg color 0), SENTINEL 100 (∉palette) elsewhere
      ScatterND(base_value, scatter_idx_val[81,4], comp_color_out.reshape[81]) → scattered_value
      Equal(scattered_value, color_ids_h[1,10,1,1]=[0..9]) → output (FREE, bool)
    Byte-identical: scattered cell → Equal gives (value==c) = the SAME one-hot; inside-grid bg
    value 0 → ch0=1 (= base_bg ch0=1 on [0:19,0:19]); outside-grid 100 → all-0 (= base_bg all-0).
    base_bg 9000→900, scatter_idx 3240→324, dropped the 9×9 re-onehot (comp_onehot_b/f). −10916 params.
(N-EXT) CROP-FRONT — the strided Slice+1×1-Conv value plane folds to ONE Einsum:
      eg = Einsum('nchw,c,hp,wq->npq', input, color_w10=[0..9], crop9, crop9)  # crop9[r,p]=1 iff r==1+2p
      comp_color_f = Reshape(eg, [1,1,9,9])    # then the EXISTING Cast→u8 + machinery, UNTOUCHED
    crop9 is the strided row/col selector (SHARED both axes, 270 params); eliminates the 3240B f32
    comp_onehot. Same lever/equation as t232.

FOOTGUNS (both hit, both in findings): (1) the banked output was uint8 (ScatterND of u8) but the
new final node is Equal→bool — must redeclare graph.output[0] elem_type=BOOL (still free). (2) the
Conv output comp_color_f already had a value_info; re-declaring it made a DUP vi → scorer returns
cost=None ("perf could not be measured") — drop the stale vi before re-adding.

LESSON: "GOLF VERDICT skip" was scoped to the ALGORITHM; the morphology machinery (Conv/Mul/
ReduceMax symmetrize) is UNTOUCHED and the +1.23 came entirely from the I/O framing (scatter a
value not a one-hot; crop-front the reader). Floored-under-lever-X ≠ floored-under-lever-Y, again.

## Floor now
base_value 900p + scatter_idx_val 324p + crop9 270p + src/tgt_masks 1458p (the morphology kernels,
irreducible without an algo rebuild) + scattered_value[1,1,30,30] u8 900B + src_vals/painted_features
[1,9,9,9] u8 729B ea + eg/comp_color_f f32 324B ea. Likely floored — the masks + the 30×30 value
canvas are the morphology's true footprint. An algo rebuild (avoid the masks) is the only further
lever and was judged not worth it pre-r204.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 6235→3226 (+0.659 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Greaterx3, Wherex3, Slicex2, Einsumx1, Castx1, Transposex1, Reshapex1, Concatx1, Gatherx1, Padx1
- working mem by dtype: u8:1991B, f32:324B, bool:243B
- dominant tensor: board30 [1, 1, 30, 30] u8 (900B)
- optimization landed on: low-precision u8 planes; works on ~9x9 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse

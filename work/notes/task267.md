# task267 — recolor shape to marker colour, erase marker (DRY @1207, merge-locked)

claude-derive 2026-06-14. Rule CRACKED & verified 264/264; construction floors ~1100
(+0.08 only) -> recorded DRY, not built. Reopen only with a crop or a sub-1000 idea.

## Rule (numpy 264/264)
bg=0 always present. Exactly one MARKER colour M (count==1, a single pixel) + exactly one
SHAPE colour S (count>1). Output: S-region -> M, marker -> 0, bg stays. Many-to-one (both M
and 0 land on 0) so it is NOT a pure channel permutation.

## Why it floors (~1100B, +0.08) — the merge is f32-locked
out[0]=in[0]+in[M] (bg+marker) needs a channel MERGE -> a 1x1-Conv / 2-operand
Einsum('jk,bkhw->bjhw', W, input) with a data-dependent (10,10) selection matrix
W = e0_col*(1-eS_row) + eM_col*eS_row (rows: 0 = "sum of all non-S", M = "in[S]"). Output is
FREE, but Einsum/Conv require W in the SAME dtype as the f32 input -> the W chain is f32:
~3 (10,10) planes @400B + the (10,) helpers ~= 1100B. vs current 1207 = +0.08. Value-plane
(V1=Conv(input,arange+1)) alternative is WORSE (full-frame (1,1,30,30) planes 900-3600B).
The f16 trick that made task389 tiny does NOT apply once a merge forces a channel-MatMul.
Candidate Einsum-W build is sound but UNVERIFIED and marginal; only worth it bundled.

## Next angle: grids are small (7x7 seen) — if max grid is small + fixed, a cropped value-
## plane re-onehot might undercut 1100. Otherwise floored for the recolor approach.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 1207→883 (+0.313 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Slicex2, Equalx2, Padx2, ArgMaxx1, Castx1, Wherex1
- working mem by dtype: bool:532B, f32:208B, u8:92B, i64:8B
- dominant tensor: y7_b [1, 10, 7, 7] bool (490B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduction-based feature extraction

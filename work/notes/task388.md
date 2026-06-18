# task388 — Slice→1×1-Conv fusion (convfuse.py, tick 20)
Old: `Slice(input)->(1,C,h,w) f32 -> Conv(K×C×1×1 weight)` — the f32 slice plane was the cost.
The 1×1 Conv is the V1-domain value-plane collapse (6x6). Fused Slice+Conv into one
`Einsum('ncHW,kc,hH,wW->nkhw', input, wkc, eyeH, eyeW)`, eliminating the slice plane, no type
change downstream. 4127 → 2877. See findings.md "Slice→1×1-Conv FUSION".

## tick50 (claude-derive 2026-06-17): FLAT-GATHER -> TWO 1D GATHERS 2863->2370 (+0.189), 266/266
The 2D periodic-tile (tile[r,c]=base[r%n,c%n]) was built by flattening: base_flat=Reshape(base,[36]),
flat_idx=row_off + col_mod = a FULL [1,1,12,12] i32 index (576B, eager-broadcast of [1,1,12,1]+
[1,1,1,12]), tile_raw=Gather(base_flat,flat_idx,axis=0). Replaced with a SEPARABLE pair of 1D
gathers: g1=Gather(base,ridx,axis=2) [1,1,12,6], g2=Gather(g1,cidx,axis=3) [1,1,12,12], where
ridx/cidx = Reshape(row_mod/col_mod,[12]). base[r%n,c%n] factorizes exactly (numpy-verified all n).
Dropped flat_idx(576)+base_flat(36)+row_off(48)+2 unused consts; the big i32 index plane is gone.
LEVER (separable-gather): a flat 2D Gather index `r*W + c` built by eager-broadcasting two 1D
ranges into a full [H,W] index plane (the t284-anti-pattern made productive) splits into two
axis-wise 1D Gathers — the per-axis index tensors stay 1D ([H],[W]) and the only full-size tensor
is the final value output (which you needed anyway). Saves the whole [H,W]*idx_itemsize index plane
(here i32 4B -> 576B gone). Applies to any periodic-tile / coordinate-remap / scatter-by-flat-index.

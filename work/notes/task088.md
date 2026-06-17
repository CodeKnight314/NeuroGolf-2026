# task088 — marker-rectangle interior, recoloured

**Cost 63906 → 9186 (+1.94, claude-derive). 267/267 exact.**

## Rule (numpy-verified 267/267)
Input has EXACTLY two nonzero colours:
- MARKER colour: always exactly **4 cells**, at the 4 corners of a
  rectangle (verified: marker cells == its bbox corners on all 267).
- SHAPE colour: a blob (>=5 cells, verified min 5) strictly inside.

Output = the **strict interior** of the marker rectangle
`g[r0+1:r1, c0+1:c1]` (r0,r1,c0,c1 = marker bbox), with shape cells
painted in the MARKER colour and everything else 0. Output is
dynamic-size, **<= 10x10 across all 267** (background >= 39 cells).
NOT the shape's tight bbox — the frame interior can be wider than the
shape (that was the first wrong theory; 63 examples differ).

## Construction (9186; work on KxK=14, Pad to 30 — output is tiny)
- marker channel = `ArgMin` of positive per-channel counts (marker=4
  is the STRICT min: shape>=5, bg>=39). shape channel = `ArgMax` of
  counts with channel0 (bg) masked to 0.
- **marker bbox via occupancy einsums** `Einsum(chVm, input,
  "k,bkrc->br" / "bc")` -> (1,30): the channel-select is folded into
  the einsum so the (1,10,30,1) ReduceMax planes never exist. bbox
  corners via the iota / 29-iota ReduceMax trick.
- **row crop fused into one f32 einsum** `Einsum(chVs, input, Sr,
  "k,bkrc,ir->bic")` -> (1,K,30): selects the shape channel AND
  selects rows r0+1..r0+K via a dynamic selection matrix Sr(K,30)
  (Sr[i,r]=Equal(r, r0+1+i)) — straight from input, NO 30x30 shape
  plane. Then threshold to bool and Gather the K interior columns
  (clamped) -> shifted shape at KxK.
- recolour with a color+1 value plane (bg->1, shape->F+1, outside->0
  via two Where), Pad to 30x30, `Equal` vs arange(1,11) re-one-hots
  for free.

## Why f32 einsums (cost note)
Any einsum that touches `input` (f32) must run in f32, so Sr/step1 are
f32 (4B) — the full einsum-crop (Sr AND Sc) costs MORE than a bool
double-Gather. The win is the HYBRID: one f32 einsum for rows (avoids
the 3600B shape plane), bool Gather for cols. Marker-occupancy einsums
are tiny so f32 is free there. 11860 (pure bool Gather) -> 9828
(einsum extents) -> 9186 (einsum row-crop).

## Hidden-set assumptions
- Output interior <= 14 (K=14, margin over observed max 10). Same
  generator for arc-gen (262 ex, max 10) and hidden -> safe.
- Exactly 2 nonzero colours; marker==4 strict-min count; shape>=5.
- Marker forms perfect rectangle corners (verified 0 violations).

Build: `scratch_task088_frameinterior.py`.

## r216 WIN — OneHot-fold selector bool (see findings r216 ONEHOT-FOLD, claude-derive)
Equal(iota[1,30], idx[a,1])->[a,30] bool ->Cast f32-> Einsum operand. idx = offset(>=0 const) +
ArgMax/ReduceMin/push(>=0) is PROVABLY >=0 (no OneHot neg-index wrap; empirical idx_min>=0 over all
examples). Replaced with Squeeze(idx,[1])->Cast(int32)->OneHot(depth=30,axis=-1). Byte-identical, NOT
WALL. Generalized builder /tmp/onehot_foldN.py (auto-detects all such chains in a net).

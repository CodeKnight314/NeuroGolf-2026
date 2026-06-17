# task035 — markers project onto a colour-8 block's perimeter

**DONE: 15363 → 6327 (+0.89, claude-derive, r76-pending). 266/266 exact.**
Build `scratch_task035_project.py`. Fixed 10×10. (Phantom-dry: only prior pass
was a harness-llm build fail.) Cleanest crush of the r75 batch.

## Rule (numpy-verified 266/266, fixed 10×10, full palette)
A solid colour-**8 rectangle** block. Single-cell colour markers sit OUTSIDE it,
each aligned with the block (same row → left/right of it; same col → above/below).
Each marker **projects its colour onto the block-perimeter cell its ray hits**
(the block's edge cell on the marker's row/col). Markers, background, and block
interior are unchanged. (Verified: block always solid; every marker aligned;
≤1 marker per row/col-side; no projection collisions.)

## ONNX construction (masked projection + overlay)
- Einsum-crop V plane (colour) to 10×10.
- block bbox bt/bb/bl/br via `ReduceMin/Max(iota·has + ¬has·big)` (task390 pattern).
- markers `markV = V · ((V>0) & (V!=8))`.
- 4 directional projections (each gives the per-row or per-col marker colour):
  - `lproj = ReduceSum_cols( markV · (iota_c < bl) )` → (N,1); rproj (iota_c>br);
    tproj = ReduceSum_rows(markV·(iota_r<bt)) → (1,N); bproj (iota_r>bb).
  - clean ReduceSum (=colour) because ≤1 marker per row/col-side.
- place each onto its edge: `cL = lproj · (iota_c==bl)` (broadcast (N,1)·(1,N) →
  (N,N)), cR/cT/cB similarly; `overlay = cL+cR+cT+cB`.
- `outV = Where(overlay>0, overlay, V)`; re-one-hot; Pad 10→30.

## Hidden-set assumptions
- Always 10×10; one solid 8-rectangle; markers single cells aligned with the
  block, strictly outside; the projection target is the block-edge cell on the
  marker's ray. (All verified across 266.)

## Reusable trick (already in findings via task390 edge-detect; reinforced)
PROJECT-ONTO-EDGE: a marker aligned with a block → mask the half-plane on the
marker's side, ReduceSum along the ray axis to pull its colour to a per-line
vector, then multiply by `(iota == edge)` to deposit it on the block's perimeter.
Cheap (no Gather/Scatter). Works when ≤1 marker per line.

Build: `scratch_task035_project.py`.

## r151 u8 partial golf (claude-derive) — 6327 -> ~5528 (+0.14)
Edge-projection overlay 10x10. LOCKS f16: Ve=Einsum(input) f32; V f16 (blk/nz/markV consumers);
markV/lV/rV/tV/bV f16 (feed 4 edge ReduceSums); rterm/rtop/cterm/clft f16 (ReduceMin bt/bl NO u8).
RECOVERS u8: proj=ReduceSum f16 -> Cast u8 (lprojU/rprojU/tprojU/bprojU); colLf/colRf/rowTf/rowBf
Cast(bool->u8); cL/cR/cT/cB=Mul(projU,maskU); o1/o2/overlay=Add; ovb=Greater(overlay,halfu) BOOL;
outV=Where(ovb,overlay,Vu8) [Vu8=Cast(V->u8) split]; outV4; oh=Equal(outV4,palU). half dual->keep
f16 + halfu(=0 threshold collapse); pal u8-exclusive -> recolor. NO value-plane collapse (oh stays
[1,10,10,10] bool 1000B then Pad(oh)=output; collapse only +0.01 here, skipped for lower risk).
264/264. LESSON: ReduceSum f16 proj outputs cast cheaply to u8 right before the broadcast-Mul - the
ReduceSum stays f16 (locked) but its small output feeds a u8 assembly.

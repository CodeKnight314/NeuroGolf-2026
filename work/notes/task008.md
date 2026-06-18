# task008 — slide color-2 shape onto anchor (cost 23288 -> 11171, +0.73, r86-pending)

Rule (bbox-contact, verified 266/266 over train+test+arc-gen): every example has EXACTLY two
colored shapes. One is color **2** (the *mover*, present in all 266); the other is the *anchor*.
They are separated along exactly one axis (137 vertical / 129 horizontal; never both, never
neither). The mover slides toward the anchor until their **bounding boxes are 4-adjacent**:
- columns overlap -> vertical slide. mover above (mr1<ar0): dr = ar0-mr1-1; else dr = ar1-mr0+1.
- rows overlap    -> horizontal slide. mover left (mc1<ac0): dc = ac0-mc1-1; else dc = ac1-mc0+1.
Per-line contact == bbox contact here (shapes never interlock), so bbox corners suffice — no
per-column ReduceMin needed.

## Construction (N=16, the banked net wasted the 30x30 frame)
- **value+1 crop** Vp1 = Einsum("nkij,ck,pi,qj->ncpq", input, arange(1,11), E, E), E=eye(30)[:16]:
  in-grid bg=1, color k -> k+1, out-of-grid=0. mover = (Vp1==3); anchor = (Vp1>=2 & Vp1!=3).
- bbox corners as f16 scalars: ArgMax(occupancy) for the min (first 1), ReduceMax(iota*occ) for
  the max. colov = ReduceMax(mcol*acol) > 0.5.
- dr/dc selected with arithmetic gating (dr = dr_v*colov, dc = dc_h*(1-colov)) — Where works too.
- **shift via one constant diff matrix** diff[i,j]=j-i (256 params, NOT memory): the shift that
  moves rows down by dr is Srow=Equal(diff,-dr); cols by dc is Scol=Equal(diff,dc) (because
  diff is antisymmetric, the col matrix reuses the same const). trow=Einsum("rk,nckq->ncrq",
  Srow,M2f); shifted=Einsum("ncrk,kq->ncrq",trow,Scol). Off-grid shifts vanish (empty matrix row).
- **output collapse**: outp1 = Vp1 + 2*(shifted - mover). At anchor: kept; at old mover cell
  (not a target): 3+2*(0-1)=1=bg; at new mover cell (was bg): 1+2*(1-0)=3; oog: 0. No ingrid
  mask, no per-color assembly. Pad outp1 -> (1,1,30,30) f16, then Equal(palp1=arange(1,11)) writes
  output directly (oog value 0 matches nothing -> all-zero).

## Why first attempt was only +0.18 (19510)
Naive build had ~13 (1,1,16,16) planes + 4 (16,16) f32 shift-construction planes + a separate
ingrid einsum + 8-plane color assembly = memory 18887. The three fixes above (value+1 collapse,
constant diff matrix, all-f16) cut memory to 10367 -> +0.73. **Lesson: on these mid-size cropped
nets the cost is dominated by intermediate COUNT × size — fold assembly into one arithmetic line
and push constants (shift/index matrices) into initializers.**

## Hidden-set assumptions
Exactly 2 colors, mover always color 2, single-axis separation with perpendicular overlap, no
post-move overlap. Holds on all 266 local; arc-gen covers the size/direction space well.
Reusable trick -> findings.md "CONSTANT-DIFF SHIFT MATRIX" + "VALUE+1 OUTPUT COLLAPSE".

## 2026-06-16 u8 output-frame demote (-> 10527, r218) [claude-derive]
Output frame Cast-before-Pad (generic_u8frame.py): value plane `outp1` (integer, range-probed,
<256) -> Cast u8 -> Pad u8 (1800B->900B) -> Equal(u8 palette) -> output. Byte-exact,
function-preserving (hidden-SAFE even if WALL). Value path ['Einsum']-locked
(no u8 kernel) -> FLOORED for further dtype at 10527. The value-path lock does NOT block the
frame; a prior value-path DRY audit (if any) is orthogonal.

## EQUAL-FOLD of the mover mask (claude-derive) — 10527 -> 10014, +0.0500. 266/266.
M2 (mover = color-2 cells) was built as ge3=Greater(Vp1,2.5); le3=Less(Vp1,3.5); M2=And(ge3,le3),
i.e. (2.5<Vp1<3.5). Vp1 is integer-valued (color+1) so this is exactly Vp1==3. Folded the 3-op
chain into one Equal(Vp1, 3.0 f32). Dropped ge3+le3 (two (1,1,16,16) bool planes, -512B) + 2 nodes.
Remaining floor: Vp1 f32 reader 1024B (input-coupled), padded u8 900B (HW=256>90 so bool-pad loses),
10x (1,1,16,16) f16 @512 (Einsum-coupled Srow/Scol/M2f/trow/shifted + signed-arith sm/sm2/outp1/Vp1h).

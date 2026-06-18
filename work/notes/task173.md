# task173 — complete partial glyphs via local axis-neighbor templates (PARKED: floors high ~65-80K)

**Status: rule fully CRACKED & verified 266/266 (numpy), but every ONNX construction floors
~65-80K vs current 78195 → at best +0.1-0.3, NOT the "+2-3" the old eyeballed note dreamed.
claude-derive attempt 2026-06-14 hit an ORT einsum OOM; analysis below. Recorded DRY. Reopen only
with a genuinely new cheap detection idea. (Supersedes the old "dynamic-kernel conv" framing — the
real rule is local axis-neighbor templates, NOT variable-glyph stamping / connected-components.)**

## RULE (branchless cascade — VERIFIED 266/266, the spec to build against)
Variable size (10x11..19x19+), same-size, same-palette, in-place; output differs by ~3.4 cells avg.
4 axes: H(left/right), V(up/down), D1(UL/DR), D2(UR/DL). For each axis:
- DETECT M[c,b]=1 iff exists cell V==c with BOTH axis-opposite-neighbors==b, b!=0, b!=c. (bijective/axis)
- cvec[b]=c (b->c map from M), bvec[c]=b (c->b map).
- COMPLETE  cc = empty*(n1==n2)*cvec[n1]        (fill empty cells where both axis-neighbors agree on b)
- STAMP     sc = empty*(bvec[n1]+bvec[n2])       (paint b onto empty axis-neighbors of c-cells)
`out = V + Max(ccH,ccV,ccD1,ccD2,scH,scV,scD1,scD2)`, then value+1 re-onehot with inGrid mask.
(neighbor n1/n2 are the two opposite axis-neighbor VALUE planes; numpy + scratch builder both saved.)

### KEY SIMPLIFICATIONS (all data-verified — reuse these, they're the wins)
1. **Cascade -> ONE Max.** Across all 266, <=2 of the 8 layers fire on any empty cell and when 2 fire
   they ALWAYS AGREE (0 conflicting values). So the priority cascade (complete H>V>D1>D2, then stamp)
   == plain elementwise Max of the 8 layers. (plain SUM is WRONG: double-counts agreeing pairs ->
   171/266. MAX is right -> 266/266.)
2. **Stamp has zero L/R overlap** (0 cells with both axis-neighbors being template sources) -> the two
   neighbor contributions sum safely (bvec[n1]+bvec[n2], no double-count); equivalently
   sc=Conv(paint,K) with paint=bvec[V] and K the 3x3 axis-neighbor-sum kernel (diag kernels do D1/D2).
3. **maskCB handles ALL detect exclusions:** M = hist(V,bcommon)*maskCB, maskCB[c,b]=1 iff
   c!=b & c!=0 & b!=0. (b=0 disagree/bg, c=0 bg-cell, b==c self all land in masked entries.)
4. value+1 re-onehot: shifted=(out_val+1)*inGrid, Equal(arange(1,11)); off-grid 0 matches no channel.
   inGrid = ReduceSum(input,axes=[1]) (one-hot -> 1 in-grid, 0 off). empty=Equal(V,0).

## WHY IT FLOORS HIGH (the construction wall — don't repeat these dead ends)
Cost is dominated by 10-channel (1,10,30,30 = 9000-elt) planes and float einsum outputs.
- **ORT multi-operand einsum OOMs (exit 137).** Folding shifts into one einsum/axis
  (`nbhx,nbhy,xw,yw,b->nhw` 5-op, diag 7-op) is MATH-CORRECT (verified to 0 err vs np.einsum on real
  cvec/bvec) but ORT picks a catastrophic contraction order and materializes a ~30^4 intermediate.
  **ORT einsum does NOT optimize contraction order; only 2-operand einsums (= matmul) are memory-safe.**
- **2-operand decomposition is correct but expensive:** each shifted one-hot S1/S2 is a named
  (1,10,30,30) plane (9000 elts; 36KB f32 / 18KB f16 / 9KB bool). Detect needs onehot_bcommon (9000)
  per axis; complete needs S1*S2 (another 9000). casting/reshaping the FREE input O to feed a matmul
  ALSO names a 9000-elt f32 plane (36KB). x4 axes -> tens of KB before any value-domain work.
- **Value-domain + Gather alternative ~= same:** shift V (value plane, cheap u8 900B) then maps via
  Gather(cvec,n1_int) — but Gather needs int32 indices (3600B/plane); n1_int/n2_int/bcommon_int over
  4 axes ~= 28-43KB. Floors ~65K too.
- Best honest estimate either way: **~65-80K -> +0.1 to +0.3 for a ~100-node, OOM-prone build.** Bad EV.

## NEXT ANGLE (only if revisited)
Need detection that avoids per-axis 10-channel planes. Untried: (a) build the 8 shiftO one-hot planes
ONCE (the 8-neighborhood is shared across H/V/D) = 8*9000 ~= 72KB still high; (b) a fixed Conv-bank
mapping (own,nbr-pair) into the 100 (c,b) bins directly. Both look >=60K. Likely just an expensive
task — deprioritize vs cheaper high-cost tasks. Files: scratch_task173_glyph.py (the OOM build),
numpy cascade verified in-session.

## DTYPE-AUDIT of the BANKED 78195 net (r136, claude-derive) — no u8/collapse win either
Reconstructed per-tensor mem via shape_inference (opset13 -> profiler-hidden). Cost is DISTRIBUTED
across ~30 (1,1,25,25)/[625] planes (8-direction scatter+matmul symmetry detector), NOT a fat
collapsible I/O. The ~17.5KB of int32 tensors (lmiH/V/X, riH/V/X, labi @2500) are ALL Gather/
ScatterElements INDICES -> must stay int32, can't u8. The f16 planes feed MatMul (cvec16 x emf*,
needs float) and linear-index Mul/Equal (FmH=FcH*rowmask then Equal arcol16; 625-range values
overflow u8). So the full-frame f16->u8 / value-plane-collapse levers do NOT apply here — the cost
is intrinsic to this construction. Confirms the high floor; reopen only with a NEW detection idea
(per NEXT ANGLE above), not a dtype pass.

## HIDDEN-SET: variable size, same-size/same-palette; glyphs use all 4 axes (diamond=diag, plus=HV).
Rule is geometric/local (NOT connected-components/flood — was mis-filed under the HARD CC class).
Principled, not a fit.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 78195→65452 (+0.178 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 16).
- ops: Andx67, Addx48, Wherex30, Castx29, Mulx15, Equalx15, Gatherx14, GreaterOrEqualx14, LessOrEqualx14, Maxx14
- working mem by dtype: f16:24000B, bool:15744B, u8:10740B, f32:7200B, i64:5568B
- dominant tensor: red6 [1, 30, 30] f32 (3600B)
- optimization landed on: low-precision f16 planes; works on ~24x24 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction

## Pass (claude-derive) DRY — priority is a SCORER ARTIFACT
Profiled the team net: value_info is EMPTY and the graph has data-dependent shapes
(TopK/ScatterND/Mod/Gather/Div/Floor). Per scorer-profiled-vs-static-divergence: lab/scorer.py
strict re-inference OVER-charges (gate reads 65452) but the real grader charges profiler-observed
(far lower). So the 1.64 slack vs floor 12698 is illusory — there is no real local headroom to gate
against here without gaming value_info (which doesn't change true Kaggle cost). Confirmed PARKED.
Do NOT reopen on the high gate-cost signal alone.

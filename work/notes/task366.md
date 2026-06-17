# task366 — constellation stamping (rule SOLVED 266/266, ONNX pending)

RULE (ref /tmp/ng/solve366b.py, 266/266):
- Input splits along its even axis into OBJECT half + CANVAS half;
  valid split = each half's bg (mode) absent from the other half.
  Object half = more non-bg cells. Bg colors VARY per example.
- Objects: 8-conn components, exactly 2 colors each (body + accent;
  counts can TIE — accent = whichever color has a matching dot
  constellation; try minority first).
- Canvas: sparse dots. Candidate placement = offset where the
  object's accent cells land on same-color dots (subset), stamp in
  bounds. ASSIGNMENT = exact cover: every dot used exactly once, one
  placement per object (unmatched objects DROP).
- Cover always solvable by UNIT PROPAGATION: <=3 objects, <=5
  candidates each, <=2 rounds (247x 1 round, 19x 2 rounds). No
  backtracking needed anywhere in 266.
- Output = canvas + stamps (full 2-color object painted).

ONNX sketch: candidate enumeration via per-color correlation convs
(363-style autocorr matching); conflicts = shared dots; 2 bounded
propagation rounds; stamping via ConvTranspose of selected anchors.
HARD: variable split axis + 60 distinct shape pairs (banked model
canonicalizes via transpose, 530 scalar nodes, TopK/ScatterND x8).
Banked cost 98360 -> est golf 50-70K = +0.4-0.7. Parked again r54 session: banked = 530-node SCALAR program (Where
x65, And x71, Gather x25, ArgMax x15, ScatterND x8, TopK x4, ONE
Conv; works on 17x17 flat 289-vectors + 321-flat canvas). Dynamic
accent-pattern x dot-field correlation has no cheap conv form (kernel
is data-dependent); banked evaluates per-dot offsets with scalar
Gather chains. Realistic golf 98360 -> 55-65K (+0.45-0.6) but it is a
multi-hour replicate-the-scalar-machine build. The 023 unit-prop
4-conv template (findings.md) covers the COVER step; the expensive
part is candidate enumeration + dynamic stamping (ScatterND). Do in a
dedicated session; prefer 370 audit / 285 build first.

## r207 — TRIVIAL tail-collapse (drop final Cast): 98360 -> 89360 (+0.096) [claude-derive] [WALL-safe]
`scratch_task366_tailcollapse.py`. The net ended: res562 (f16 [1,1,30,30] value plane) -> Equal(chrange
palette) -> equ563 ([1,10,30,30] bool, 9000B) -> Cast(to=f32) -> output (f32). equ563's SOLE consumer
was that Cast. Made the Equal write DIRECTLY to `output` (bool) and dropped the Cast => equ563 vanishes
(becomes the FREE `output` tensor), -9000B. Byte-identical: scorer thresholds output>0.0, accepts bool
(verified via scorer.evaluate ready=True both old/new). HIDDEN-SAFE on WALL: the computed function is
preserved exactly, only the terminal dtype/naming changed. NOTE: t366 inputs are up to 34 wide (width-
halving task); the manual onehot double-check helper can't encode >30 grids, but scorer.evaluate (the
official grader port) is authoritative and both nets pass.
DEFERRED (dedicated session): the 5 add-ScatterND bincounts (sca354 = ScatterND(zerosV f32 [321],
res353, ones32u) reduction=add, counts <= 32 fit u8) are u8-demotable, plus f16/i64 index optimization
across the 530-node graph -> a much bigger win available, but needs careful downstream tracing of every
count chain. con1/red5 [1,1,30,30] f32 input-readers (Conv/ReduceMax) are reader-walled.

### NEXT-TICK deepening plan (census done r207, build next):
5 add-ScatterND bincounts, ALL with f32 updates -> Gather:
  - sca354 / sca433 / sca509: base=zerosV[321], updates=ones32u (32 ones) -> counts <= 32 < 255 =>
    U8-SAFE. Demote base zerosV->u8, updates ones32u->u8, each sca[321] (1284B f32 -> 321B u8) + their
    Gather count planes -> u8. ~-3000B.
  - sca46 / sca51: base=zeros11, updates=ones289 (289 ones) -> counts CAN reach 289 > 255 => U8 OVERFLOW
    RISK on hidden set. Keep f16 (289 < 2048 exact). zeros11/ones289 -> f16, sca46/sca51 -> f16.
CAUTION: the f32 planes (con1/red5 [1,1,30,30] input-readers, sca* bincounts) lack static value_info
(profiler-inferred), so retype by NODE-GRAPH tracing each chain's downstream consumers + boundary casts,
not by editing value_info. con1=Conv(input,wcol), red5=ReduceMax(input) are reader-walled f32 (keep).
Also the 4 'none'-reduction ScatterNDs (con395/con472/con548 writes) — check their data dtype for f16
demote. Est another +0.2-0.4 on top of the tail-collapse. WALL but function-preserving = hidden-safe.

### r208 BUILT — u8-bincount demote done (89360 -> 83870, +0.0634, adopted) [claude-derive]
`scratch_task366_u8bincount.py`. The +0.2-0.4 estimate was OPTIMISTIC — fresh memprof showed the
demotable f32 is only ~5490B: sca354/sca433/sca509 ([321] hist, 1284B ea) + their Gather counts
gat355/gat434/gat510 ([289], 1156B ea). zerosV[321] (all-zero base) and ones32u[32] (all-one updates)
are shared by EXACTLY those 3 add-scatters (verified), counts <= 32 < 255 => u8-safe. The 6 tensors have
NO static value_info (profiler-inferred), so the edit is MINIMAL: retype just the two shared inits
f32->u8 and the u8 dtype propagates through ScatterND->Gather at runtime; the existing Cast(->f16) on
each count absorbs the u8 input byte-identically. Pinned u8 value_info on the 6 for the static scorer.
CORRECTIONS to the census: sca46/sca51 bases are zeros11[11] with ones289 updates -> tiny [11]=44B
(NOT [289]); demoting them saves ~0 and risks u8 overflow (289 ones) -> LEFT f32. con395/con472/con548
turned out to be f16 already (none-reduction writes), not f32 -> nothing to demote. con1=Conv(input)/
red5=ReduceMax(input) [1,1,30,30] f32 input-readers reader-walled (kept). t366 now at 83870; remaining
mem is f16 42532 (morphology, Div/Mod/ArgMax/Conv island-fragmented = vdemote-risky), i64 15768 (scatter
indices, locked), bool 14673 (1B already). Likely floored under dtype now; only a structural plane-count
fold (lever O) on the 71 And/65 Where bool planes could go further (expensive deep audit, deferred).

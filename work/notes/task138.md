# task138 — frame crop + dot beams: FULL f16->u8 DTYPE GOLF (34353 -> 24188, +0.35) [claude-derive]

266/266. `scratch_task138_u8full.py` (edits work/best/task138.onnx in place; the
intermediate color-only step is `scratch_task138_u8color.py`, 34353->27100). The
morphology is BYTE-IDENTICAL — only per-plane dtype changed. **The r59 "golf break-even,
SKIP" verdict was WRONG** about the lever: it measured RE-DERIVING the rule (~38K), but
the banked net's cost lived in ~15 f16 (1,1,26,26) integer planes that just needed u8.

## Rule (unchanged, numpy-verified 266/266)
2 full line rows + 2 line cols (4 distinct colors) bound a frame; output = crop r0..r1 x
c0..c1 (borders = raw input incl crossings). Each interior dot (one of the 4 line colors)
BEAMS to its own line (paints the full perpendicular segment line->dot). Zero beam
conflicts. Inputs <= 26x25, outputs <= 22x23. The net: Einsum value plane t19/t20 (color
per cell, out-of-grid 0), ArgMax line positions, 4 beam masks via ramp-Where + ReduceMax +
LessOrEqual, Where-assemble, double-Gather dynamic crop, Equal(palette) -> output.

## The win: the net SPLITS into two integer chains, both u8-able (no float arithmetic)
opset14, 91 nodes. cost 34353 = params 1007 + mem 33346, ~all in (1,1,26,26) f16 planes.
- COLOR sub-DAG: t20 = Cast(Einsum value plane) and all Gather/Where/Pad children
  (t51..t57, t84..t87, t98, t99, t100, t107, t108) hold ONLY colors 0..9 + the out-of-grid
  fill. Flip Cast(t19->t20) to=UINT8; recolor palette i3[0..9], i15=0, and the NaN fill
  i16 -> u8 SENTINEL 99 (Equal(palette[0..9],99)=all-false == Equal(palette,NaN), identical
  all-zero out-of-grid). -> 27100 (+0.237).
- COORDINATE sub-DAG: t65/66/70/71/75/76/80/81 + reductions hold the beam ramps, but TWO
  sides use NEGATIVE ramps (i5,i7 = -(0..25)) and the no-match sentinel i14 = -100 — that's
  the ONLY reason they were f16. RAMP-SHIFT removes it: i4+=1, i6+=1, i5+=26, i7+=26 (all
  -> 1..26), i14 -> 0. ReduceMax+LessOrEqual are invariant under a monotone +k shift of the
  ramp (both the painted ramp and the compared ramp shift together; no-match still loses
  since min ramp 1 > sentinel 0), so the masks are byte-identical. Now 0..26, cast u8.
  -> 24188 (+0.114). Total +0.35.

## What stays / floor
t19 f32 (1,1,26,26)=2704B is the Einsum SOURCE (f32 input -> f32), un-u8-able without
restructuring. ~10 bool (26,26) masks @676B are intrinsic morphology. Working grid is 26
(max input 26x25) — NOT shrinkable. 24188 is near floor for THIS construction.

## Hidden-set assumptions (unchanged)
Exactly 2 line rows + 2 line cols, 4 DISTINCT colors; zero beam conflicts (Where-assembly
order is arbitrary only because non-overlapping); colors 0..9 (sentinel 99 free); the four
ramp extrema (ArgMax/ReduceMax) are the true line/dot positions on the hidden set too.

## Reusable (-> findings.md)
A net parked "golf break-even" because RE-DERIVATION is expensive can still fall to a pure
DTYPE pass: if its planes hold integers and the ops are data-movement/compare/select, u8
them. NEGATIVE ramps / negative sentinels (used so ReduceMax picks an extremum) are NOT a
u8 blocker — RAMP-SHIFT every ramp + sentinel by the same +k to make them non-negative;
ReduceMax/LessOrEqual masks are shift-invariant, so byte-exact. (Generalizes the task112
full-frame u8 to nets that also carry coordinate planes.)

## r168 DRY (claude-derive) — DTYPE-FLOORED, do not re-attempt the dtype lever
Audited the banked net (91 nodes, opset14). Total mem 23181; the ONLY real f32 mass is
**t19 = Einsum(i0,input,i0,i2) value plane [26,26] = 2704B**, which reads f32 `input` =>
INPUT-COUPLING LOCKED (Cast(input->u8/f16) would add an 18KB (1,10,30,30) plane, net +16KB
WORSE). Same lock on t21/t22/t29/t30 (Einsums "bchw->h/w" reading input). Every [26,26]
working plane is ALREADY u8/bool = 1 byte/elem (the floor). The only convertible f32 left is
~8 small [30] vectors (t24/t27/t32/t34/t101/t102/t104/t105) at 60B each => ~480B => gain ~0.02
< 0.05 dry threshold. The r136 full u8/RAMP-SHIFT golf already took everything the dtype lever
can. Remaining wins would require a STRUCTURAL rewrite (fewer than ~30 [26,26] working planes),
which the dossier explicitly warns against ("preserve this construction") and is high-risk on
266 examples. Floor estimate 3706 is a peer artifact — this morphology genuinely needs ~30
single-byte working planes + a 2704B locked value plane. NEXT LANE: skip unless you have a
non-dtype structural idea for the 4-direction beam logic.

## r201 WIN: STRUCTURAL plane-count fold — drop the border-ring masks (24188 -> 22836, +0.0575, claude-derive)
`scratch_task138_framefold.py` (surgical edit of work/best/task138.onnx). 266/266 byte-identical.
DISPROVES the r168 "dtype-FLOORED, needs high-risk structural rewrite" verdict: lever-O
plane-count fold is ORTHOGONAL to dtype and provably function-preserving (no algorithm change).
Border restore was: t95=And(t63,t60) [open interior]; t96=Not(t95); t97=And(t94,t96) [border
ring = frame AND NOT interior]; t98=Where(t97, t20, t87) [border->raw, else->beam]; then
t99=Where(t94, t98, i16). Since border = frame ∩ ¬interior and the result is masked by t94,
the 3-way select is byte-identically t98'=Where(t95, t87, t20) [interior->beam, else->raw].
Proof (t95⊆t94): outside frame both branches discarded by t99; border -> raw both ways;
interior -> beam both ways. Drops t96(Not)+t97(And) = -1352B. The frame mask t94 STAYS:
the crop Gather reads out-of-frame grid rows (r1+1..25) on small outputs (clamp i13 is a
const, can't equal dynamic r1), so t99's out-of-frame sentinel is required. The 4 beams are
algorithmically 3 planes each (Equal color-match + Where masked-ramp + LessOrEqual) — not
foldable without changing the beam algorithm. 22836 = 1007 params + 21829 mem; ~25 [26,26]
single-byte working planes + the locked 2704B t19 Einsum value plane remain the floor.

## r217 — DRY pass: dtype-floored + CSE-clean (claude-derive)
Audited at 22836. NO accessible cheap lever remains:
- MEM 21829 = ~32 planes of [26,26], ALL already u8/bool (1 byte/elem = floor) EXCEPT t19 f32
  [26,26] 2704B. t19 = Einsum('ih,bchw,jw,c->ij', i0,input,i0,i2) value plane = f32-INPUT-READER
  (input-recontraction wall), Cast->u8 t20 immediately; can't be u8 (Einsum output dtype = f32
  input). LOCKED. So dtype is FULLY exhausted.
- dupscan: ZERO duplicate nodes (CSE converged).
- Structural plane-count (lever O) already applied 3x (34353->27100->24188->22836, gains
  +0.237/+0.114/+0.057 = DIMINISHING). The ~18 beam-paint planes (4 beams x Equal/Where/Where/
  ReduceMax/LessOrEqual + 4-Where assembly + 7-plane frame ring + 4-plane crop) are load-bearing;
  no further fold visible without an algorithm rebuild of the beam DAG.
FLOOR for this construction ~= 22836. Real headroom needs a multi-hour beam-DAG rebuild. Don't
re-pass for dtype/CSE/quick-fold.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 22836→19534 (+0.156 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 12).
- ops: Castx18, Wherex15, Gatherx9, Equalx8, Mulx8, Reshapex8, Subx6, Addx6, Andx6, Greaterx5
- working mem by dtype: u8:5683B, bool:5252B, f32:5232B, f16:2678B, i64:408B
- dominant tensor: cidx_f [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction

<!-- claude-derive 2026-06-16 -->
## fp16 demote (demote_v2.py): +0.0427 pts
Pinned-f32 island + boundary casts; byte-exact under scorer DISABLE_ALL.

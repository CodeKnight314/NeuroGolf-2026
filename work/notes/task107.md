# task107 — dynamic-k upscale + corner rays (cost 72651 -> 21941, +1.20)

Rule: 5x5 -> 5k x 5k, k = #distinct nonzero colors on frame (row4+col4) + 1,
k in 2..6. Output = nearest-neighbor kx upscale of the whole input, plus
diagonal 2-rays leaving the 4 corners of the scaled 2x2 block, traveling
through zeros until first nonzero cell or the 5k edge. Verified 266/266.

Construction:
- k: per-channel frame presence (2 Slices + ReduceMax + Max), masked
  ReduceSum + 1.
- **Dynamic-k nearest-neighbor upscale**: idx = Cast(Min(Floor(iota30/k),4))
  computed ONCE as (30,) int64, then TWO Gathers (axis 2, axis 3) on the 5x5
  value plane -> (1,1,30,30) f16. No GridSample, no Pad; ~2.4KB total.
- Rays: TL/BR corners share diagonal r-c = brk-bck; TR/BL share anti-diag
  r+c = brk+(bc+2)k-1. Extract each diagonal as a (1,1,30,1) vector via
  GatherElements(G2, clamp(i-D), axis=3); zero-run visibility via f32 CumSum:
  TL ray iff S(corner-1) - S_excl(i) == 0 (S_excl = S - nz, no Pad shift),
  BR iff S(i) - S(corner) == 0; bounds masks i,c in [0,5k). Gather index -1
  (brk=0) wraps harmlessly — masked by i<0 ray emptiness.
- Paint: Equal(ciota, cmraw) broadcast AND rowflag — all bool until one final
  cast. V = G2 + 2*ray + 100*(i>=5k) + 100*(c>=5k); Equal palette.

Params 131, memory 21810. First-try ORT match.

## v2 ADOPTED (cost 15584, was 21941, +0.35) — scratch_task107_upscale2.py
Same rule/structure; modernized: value plane + block position + frame-k
all via einsums (Slices/Conv dropped); rays folded as Where(ray, 2, G2)
(rays only cross zeros — one Where replaces cast+mul+add 5.4K chain);
out-of-grid = ONE NaN Where on Or(i>=5k, j>=5k) (replaces +100 offset
planes); everything rank-2. Equal(V, palette) stays the free output.

## u8 VALUE-CHAIN + int64->int32 indices (15491 -> 12069, +0.250, claude-derive, r180). 266/266.
`scratch_task107_u8idx.py`. Function byte-identical surgical conversion. THE KEY LESSON:
the generic /tmp/u8_convert.py FAILED on this net (InvalidGraph: a `Greater` in the diagonal-
ray logic bound float16 vs float) -- but that does NOT mean u8 is floored. The VALUE chain
(color planes) is SEPARABLE from the ray-coordinate logic. Converted ONLY the value chain,
left the f16/bool ray machinery untouched:
- value chain t39->t45->t46->{t65,t91,t116}->t120->output is Gather/GatherElements/Where/
  Equal -- all u8-safe (task114 already proves u8 GatherElements works in this ORT). The 3
  full-frame value planes t46/t116/t120 [30,30] f16 (1800 each) -> u8 (900 each) = -2700B.
- value source: Cast t38 f16 -> u8 (colors 0..9).
- i18 Greater threshold 0.5 -> u8 0  (Greater(color_u8,0) == nonzero, identical to >0.5).
- i17 = NaN out-of-region SENTINEL -> u8 255: Where fills 255 (out of palette {0..9}), the
  final Equal(255, palette) is all-false -> empty cell, SAME function as NaN (Equal(NaN,*)=F).
  (u8 has no NaN; any value >9 is an equivalent empty-sentinel.)
- i12=2 DOUBLE DUTY: used in coord Adds (t36+i12, needs f16) AND as Where fill color 2.
  SPLIT into i12 (f16, Adds) + i12u (u8=2, Where). Don't force one dtype on a shared const.
- 5 index casts int64->int32 (Cast to=7 -> to=6): t43/t44, t59, t60, t64, t90 are all
  Gather/GatherElements indices (values <30), int32 halves them (8B->4B/elem).
- DEAD-INIT HYGIENE: repointing leaves the old f16 consts (i18/i17/i5) unused -> MUST remove
  from g.initializer (the grader counts ALL initializers as params; ORT's load-time DCE does
  NOT shrink the FILE the grader parses). Patched value_info dtypes IN PLACE (no re-infer).
The ray-extension machinery (~9 full-frame bool/f16 planes, the CumSum/And/Or/Less rays) is
the remaining mass; slack still ~1.8 above floor but that needs a structural ray redesign.

## r198 STRUCTURAL PLANE-COUNT FOLD (12069 -> 8781, +0.318, claude-derive). 266/266 byte-identical.
`scratch_task107_planefold.py`. The "structural ray redesign" the v3 note called for. The net was
already at the u8 floor (9 dominant tensors all [30,30] @900B = 1 byte/elem floor), so DTYPE was
exhausted; the only lever left was reducing the COUNT of full-frame planes. Two byte-identical folds
removed 4 of the 9:
- **RAY-FOLD (-2 planes):** each ray was `Equal(coliota[1,30], t61[30,1]) -> [30,30]` THEN
  `And(., visibility[30,1]) -> [30,30]` (2 full planes per ray * the And). Fold the And INTO the
  Equal by pre-masking the per-row target column at VECTOR size: `mc = Where(vis[30,1], t61[30,1],
  99) -> [30,1]`, then `Equal(coliota, mc) -> [30,30]` (one plane). Invisible rows get col=99 (not
  in coliota 0..29) => all-false, same as the And. Drops t87/t88/t113/t114 -> e1/e2.
- **OOG-FOLD (-2 planes):** out-of-grid sentinel was `Or(rowOOG[30,1], colOOG[1,30]) -> [30,30]`
  (t119) + `Where(., 255, value) -> [30,30]` (t120). Fold it into the upscale INDEX instead: Pad the
  [5,5] u8 value source to [6,6] with sentinel 255, and route OOG coords to index 5 via
  `new_idx = Where(coord>=5k, 5, base_idx)` ([30], cheap). The shared index covers BOTH Gather axes
  (square upscale) so ONE Where handles row- AND col-OOG; the sentinel row/col paints OOG cells
  directly in t46. Rays are structurally in-bounds (their masks already require row<5k AND
  diag-col<5k via t81/t82) so they never touch an OOG cell => exact. Drops t117/t118/t119/t120;
  output = Equal(t116, palette) directly.
Floor now = 5 [30,30] planes (t46 value, e1/e2 diag Equals, t115 ray-Or, t116 painted value) = 4500B
+ ~30 small [30,1]/[30] vectors. The 5 are irreducible: var-output up to 30x30 forces the value
plane, and the 2 diagonals + Or + paint are the genuine 2-D ray geometry. SLACK NOW ~1.0 is
peer-inflation (peers 083/108 are ray-LESS GridSample upscales @1800) -> FLOORED, do not re-attempt.
FOOTGUN that cost a build: the scorer's calculate_memory has a uniqueness check that returns
None ("performance could not be measured") on ANY duplicate value_info name -- when re-adding a vi
for a tensor whose name already had one (t46/t115), DROP the old vi first.

## r215 SCATTER-FOLD (8781 -> 6950, +0.234, claude-derive). 266/266 byte-identical.
`scratch_task107_scatter.py`. OVERTURNS the r198 "5 planes irreducible, FLOORED do-not-re-attempt"
verdict — that conclusion never considered ScatterElements. The 3 ray-mask planes e1/e2/t115 existed
only to EXPAND a per-row paint column into a 2-D mask for the paint Where. Instead, SCATTER color 2
directly at the already-computed clamped int32 paint columns (t64, t90) with visibility-gated updates:
  g1 = GatherElements(t46, t64, axis=1)   [30,1] u8   (existing value at ray1 col)
  u1 = Where(t86, 2u8, g1)                [30,1] u8   (2 if visible else existing -> scatter no-op)
  s1 = ScatterElements(t46, t64, u1, axis=1)  [30,30] u8
  g2 = GatherElements(s1, t90, axis=1); u2 = Where(t112, 2u8, g2)
  t116 = ScatterElements(s1, t90, u2, axis=1) [30,30] u8 ; output = Equal(t116, palette)
Removed e1/e2/t115 (3x900 bool) + mc1/mc2 (f16[30,1]) + dead inits i7,sent99 (-31 params); added s1
(900) + tiny gathers/wheres. Net -1831B. BYTE-IDENTICAL: t64=clamp(t61) and t86 (visibility) already
AND-s the in-grid bounds (t80/t81/t82) so when a ray is visible the clamp is identity => same paint
column as the old Equal(coliota, t61); when not visible u=existing => scatter writes the same value
(no-op), matching old Equal(coliota,99)=all-False. ScatterElements u8 verified in local ORT (266/266);
GatherElements u8 was already used (t65). ⚠️ Keep the TWO sequential scatters (g2 reads s1, post-ray1):
a single [30,2]-index scatter is UNSAFE when t64[r]==t90[r] with ray1 painting + ray2 a no-op (dup
index, last-write-wins would overwrite ray1's 2 with the stale original). s1 is therefore required;
3 planes (t46/s1/t116) is the scatter-approach floor.

## r215 (stacked) f16 VISIBILITY-CHAIN DEMOTE (6950 -> 6342, +0.092, claude-derive). 266/266.
`scratch_task107_f16vis.py` on top of the scatter net. The two ray zero-run visibility chains
(t67/t68/t69/t70/t71/t75/t76 + t93/t94/t95/t96/t97/t101/t102, all f32 [30,1]) carry CUMULATIVE
NONZERO COUNTS (CumSum of 0/1 flags) along each diagonal, Gathered/Subbed/Equal-vs-0. All values are
ints 0..30 -> EXACT in f16 -> byte-identical. 14 tensors 120B->60B, i10(=0) -> f16 (its only 4
consumers are these Equals). f16 CumSum kernel IS present in local ORT (probed). -608B.
Net task107 this session: 8781 -> 6342, +0.324 (scatter-fold + f16-vis).

## claude-derive DRY (2026-06-16): at true floor — no safe lever left.
memprof: 5963 mem + 379 params. Bulk = 3 sequential [30,30] u8 scatter planes
(t46 upscale base + s1 ray1 + t116 ray2 = 2700B). Checked every lever:
- f32 (340B: t23/t24/t25/t29/t32/t33/t38) are ALL Einsum outputs of the f32
  `input` -> structurally f32; demoting needs an 18K input-cast. Dead.
- CumSum ray-visibility chains (t67/t68/t93/t94) ALREADY f16 (the +0.0915 pass
  spent this lever).
- Gather/Scatter indices already int32 (4B floor; no int16 kernel).
- MERGING the two ScatterElements to kill s1 (-900B) is UNSAFE: the main-diag
  (t64) and anti-diag (t90) ray columns COINCIDE on the center row -> duplicate
  scatter index -> opset-14 ScatterElements reduction='none' is UNDEFINED on
  duplicates (ORT-version-dependent; not Kaggle-safe). Do not attempt.
Slack 1.26 is ILLUSORY (peer floor 1805 from simple-upscale t304/t123 with no
ray-casting). Task is algorithm-floored. Skip unless a cheaper ray primitive.

# task284 — facing claws (SOLVED r50 session: 62853 -> 42750, +0.39)
## r189 F16→U8 DEMOTE (lever L): 42690→30745, +0.328 BANKED. 5 elementwise Max were the only
## u8-blocker → Max(a,b)=Where(Greater(a,b),a,b); f16 body is colors 0-9 → u8. Byte-identical
## (266/266 DISABLE_ALL). Tool /tmp/u8_demote.py. Floored now. See findings lever (L).

RULE (read off the banked 125-node graph): two colored dots sharing a
row (or column). half = (dist-2)//2; near wall = near dot + half;
far wall = near wall + 3. Each dot grows a claw toward the other in
its own color: stem (dot -> its wall), 5-wide crossbar at the wall
(+-2 perpendicular), 2-cell hooks on the outer rows/cols pointing
inward. OUTPUT = claws only (stems cover the dots; rest 0).

ONNX (42750 = 127p + 42.6Km, scratch_task284_claws.py): bbox extremes
via binarized ArgMax fwd/rev; dot colors via double-Gather scalars;
walls via int scalar arith ((d-2)//2 replaces banked's 30-entry
half_bank LUT); VALUE-CARRYING VECTORS: per geometric term, the col
(row) condition vectors of BOTH arms are scaled by their dot color
and summed BEFORE the outer product -> one f16 plane per term (3 per
orientation) instead of per-arm bool masks + uint8 Where chain +
int64 ArgMax label planes. Max-combine (overlaps are same-color);
orientation gates same_row/same_col; V3 = V2*Occ + Occ, pal-Equal.

## r208 WIN — lever P2 strip-rebuild the occupancy plane: 30745 -> 27435 (+0.1139) [claude-derive]
`scratch_task284_p2strip.py`. memprof showed two f32 [1,1,30,30] readers (3600B ea) dominating after the
r189 u8 demote. t13=Conv(input, arange[0..9]) = the VALUE plane (per-cell color) — genuinely reader-walled
(not separable), LEFT. t15=Conv(input, ones[1..1]) = the OCCUPANCY plane (sum over the one-hot channels =
exactly 1 at every in-grid cell, 0 in the zero-pad); its SOLE consumer was Cast->u8 (t16). Since an ARC
grid is ALWAYS a solid origin rectangle, occupancy is SEPARABLE: in_grid[r,c]=row_present[r]&col_present[c].
Rebuilt t16 = Mul(Cast(ReduceMax(input,[1,3])->u8), Cast(ReduceMax(input,[1,2])->u8)) — two 120B f32 strips
+ tiny u8 casts instead of the 3600B full plane. Byte-identical on EVERY valid one-hot (266/266), so
hidden-safe despite the variable grid. t13 (value plane) still f32-walled; net likely floored now.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 27435→21376 (+0.250 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 16).
- ops: Andx24, Equalx19, Wherex14, Orx10, ReduceSumx8, LessOrEqualx8, Addx6, Greaterx4, Subx4, GreaterOrEqualx4
- working mem by dtype: bool:10682B, f16:6520B, f32:4080B
- dominant tensor: idx32 [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction

## tick49 (claude-derive 2026-06-17): DRY — bg=Min->And "simplification" BACKFIRES
Tried bg = Min(Where(rowIn,0,-1), Where(colIn,0,-1)) -> Where(And(rowIn,colIn),0,-1).
266/266 byte-exact BUT cost rose (profiled 27142->27802). REASON: rowIn/colIn are
RANK-REDUCED ([1,1,30,1] & [1,1,1,30]); Min is the only op that broadcasts them to full
[1,1,30,30] (one big plane). And(rowIn,colIn) forces an EARLY full-size broadcast -> rcIn
[1,1,30,30] bool (900) PLUS bg [1,1,30,30] (1800) = two big planes. LESSON: Min/Max of two
rank-reduced indicator/sentinel planes is CHEAPER than Where(And(...)) because the reduction
broadcasts lazily — never collapse a lazy-broadcast Min/Max into an eager And. Also: this net
is empty-value_info; lab/scorer.py strict-static OVER-charges it (21316 reported, train+test
profiled ~21222) and ANY graph edit perturbs the static over-approximation, so gate the TRUE
profiled cost via /tmp/stamp_vi.py (profiler shapes + onnx-inferred dtypes) before trusting
scorer.evaluate. Real headroom here = crop 30->24 (grids max 23x24) = full 113-node rebuild.

<!-- claude-derive tick56 -->
## claude-derive adoption (2026-06-17): cost 21316 → 16963 (+0.2284 pts)
FIXED-30x30 → BBOX-MAX CROP REBUILD (new structural lever). t284 (glyph-detect/recolor) ran every
plane at 30x30 (~10 planes: glyphV/H, bg, pH, finalIdx, stem/bar/wing V&H) but grids are <=23x24.
Cropped ALL working planes to 24x24: idx32 Conv→Einsum-crop [1,1,24,24] (tick52), R/C iota consts→
24-sized, rowGsum/colGsum ReduceSum(input)→Slice axis2/axis3 to 24, finalIdx [1,1,24,24]→Pad to
30x30 with sentinel -1 (matches original bg=-1 → Equal(levels)=all-zero in padding). 266/266.
WHY SAFE: bbox detection uses Where-sentinels (Rlo/Clo=99 empty, Rhi/Chi=0, bg=-1) so reductions
are invariant to cropping empty rows/cols beyond the grid; content is top-left placed.
REQUIREMENTS: (1) grids bounded <=KxK over ALL examples (probe max h,w); (2) reductions use
sentinels OR don't depend on cropped region; (3) top-left placement. Pad value = a sentinel not in
the Equal palette so padded region → all-zero one-hot. FOOTGUN: Slice the correct axis — rowGsum
[1,1,30,1] is axis2, colGsum [1,1,1,30] is axis3 (collapsing wrong axis → 0/266).

## tick84 padded-plane INT8 demote — claude-derive 16963→16639 (+0.019), 266/266 exact, gated+adopted
Pad(finalIdx f16 (1,1,24,24) [-1,10] int, fill=-1.0)→padded f16 1800B; Equal(padded,[0..9])→out. -1 is
the nothing-sentinel (in-grid + pad fill). Values span [-1,10] so u8 can't hold -1 → demote to INT8
(verified int8 Pad+Equal work in local ORT): Cast finalIdx→int8, Pad int8 -1, Equal vs int8 [0..9].
1800→900B (minus 576B int8 cast plane). When a padded f16 plane has a NEGATIVE sentinel, int8 demote
still halves it (just net-smaller win due to the larger cast plane).

# task343 — horizontal period tiling (SOLVED, 266/266)

cost 27336 (exact-compress) -> 6836 (claude-derive,
scratch_task343_tiling.py), gain +1.39 (session record).

## Rule (derived from data, numpy-verified 266/266)
FIXED 5x15 grid (all 266 examples). The input shows a horizontal
pattern in its leftmost columns (the filled prefix) then color-0
padding; the output continues that pattern's MINIMAL period across
the full 15 columns.
- filled width Wf = (last column with any nonzero cell) + 1.
- p = smallest period in 1..15 with V[:,c]==V[:,c-p] for all c in
  [p, Wf).
- output[r,c] = input[r, c mod p].
Observed periods {1,2,3,4,6,8}; filled width 6..14 (sometimes only
1.5 periods shown — smallest-consistent-period detection still
resolves it).

## Architecture (6836 = 1150 params + 5686 B, 5x15 frame)
- V plane (1,1,5,15) via non-square einsum: Er=eye(5,30), Ec=eye(15,
  30), equation "ih,bchw,jw,c,x->bxij" -> V[i,j]=color+1.
- KEY TRICK — per-column base-11 CODE collapses the period scan from
  5x15 planes to 1x15 vectors. colcode = ReduceSum(V * [1,11,121,
  1331,14641] over rows) in f32 (max 161050, exact; would OVERFLOW
  f16's 65504 — must be f32). Two columns are identical iff codes
  match, so each candidate compares (1,1,1,15) vectors, not planes.
  Cut memory 10278 -> 5686.
- Period scan: for cand in 1..15, shifted=Gather(colcode, clip(iota-
  cand,0,14)) [shift indices are BUILD-TIME constants]; eqcol=Equal
  (colcode,shifted); valid prefix = (c>=cand const) * (c<Wf);
  consistent iff #valid == #(valid & eq) (avoids the filled/tail
  boundary false-mismatch). Concat 15 flags -> ArgMax picks the
  SMALLEST consistent cand (ArgMax returns first max) -> p = idx+1.
- Tile: idxout = Mod(iota_i64, p); Gather(V, idxout, axis=3) ->
  tiled; Pad to 30x30 (pad value 0 -> out-of-grid all-channel-0);
  Equal palette -> output. Pad is 1800B = ~32% of cost.

## Footguns
- colcode MUST be f32: base-11 code of a 5-row column maxes at
  161050 > f16 65504. V itself stays f16 (values <=10, exact).
- consistency via count-equality (#valid==#valid&eq), NOT a raw AND
  over all columns — the zeroed tail (color0) would create a false
  mismatch at the filled/tail boundary for cand>0.
- ReduceMin/ReduceMax axes are ATTRIBUTES (opset14); ReduceSum axes
  is an INPUT.

## Hidden-set assumptions
- Always 5x15. Pattern is purely horizontally periodic; the input's
  filled prefix shows >= ~1 full period (enough to disambiguate the
  minimal period). Period <= 15. Holds on all 266 local examples.

## r152 u8 value-chain golf (claude-derive) — 6836 -> 5936 (+0.14)
168-node net but the VALUE chain is tiny & clean: the 31 ReduceSums + ArgMax + Mod are ALL in the
INDEX chain (t222->ArgMax->Add->Mod->t225), SEPARATE from the value plane. Value: t12=Einsum(input)
f32 [1,1,5,15] -> t13=Cast -> t226=Gather(t13,t225) -> t227=Pad [1,1,30,30] 1800B -> Equal(t227,i4).
t226 in [1,10]=color+1 (0=free pad/out-of-grid sentinel). u8: t13 DUAL-USE (ReduceMax t18 + Gather)
-> SPLIT keep t13 f16 + t13u=Cast(t12->u8) for Gather; t226/t227 inherit; Pad default value 0 (u8);
palette i4->u8. Pad 1800->900 + t226. 266/266. LESSON: node COUNT (esp ReduceSum/ArgMax/Mod count)
is NOT the EV signal - TRACE THE PAD-INPUT (output-writer) CHAIN; if the heavy ops are index-side
(feed a Gather INDEX, not the Gather data), the value plane is a clean u8 target.

## tick59 bool-pad — claude-derive 5188→5038 (+0.029), 266/266 exact, gated+adopted
Tail Gather(t13u,t225)→t226(1,1,5,15)u8; Pad→t227(30x30)u8 900B; Equal(t227,[1..10])→out. HW=75<90 ⇒
Equal first at 5x15 → onehot(1,10,5,15) bool 750B, Pad bool→output. Drops 900B t227 for 750B onehot.

# task370 — diagonal motif re-stamping (SOLVED, 266/266)

cost 61869 (banked 779-node scalar machine + ScatterND/TopK) -> 28051
(claude-derive, scratch_task370_diagstamp.py), gain +0.79.

## Rule (derived from data, numpy-verified 266/266; probes on ALL 266)
3 colors per grid (<=20x20): bg = majority, motif = ALWAYS color 0,
accent = a SINGLE seed cell. Direction d = sign(seed - motif bbox
center), always strictly diagonal. c* = motif cell minimizing
dr*r + dc*c (the corner cell opposite the travel direction; unique
after tie-break min r). delta = seed - c*; always |dr| == |dc| in
2..5. Output = input + motif shape re-stamped in ACCENT color at
offsets k*delta (k = 1, 2, ...), cropped to the grid. Stamps never
hit non-bg cells except the seed itself (probe: 0 non-seed
collisions) -> unrestricted paint is safe.

## Architecture (28051 = 748 params + 27304 B, 20-frame)
- V1-domain einsum plane (E20 x input x E20 x arange 1..10).
- bg = ArgMax(channel counts); accent value = ReduceSum(arange *
  present * not-bg) (motif=0 contributes nothing).
- seed/extents: ReduceMax row/col flags + ArgMax fwd / rev-Gather.
- c*: score plane = 32*(drs*iotaR + dcs*iotaC) + iotaR (tie-break
  baked into the functional, exact in f16), Where(motif, score, 2000),
  flat ArgMax of Neg -> Div/Mod 20 -> (r*, c*). delta = seed - c*.
- Stamping: LOG-DOUBLING BOOL SHIFTS. S = motifb; for m in 1,2,4,8:
  S |= shift(S, m*delta)  (covers k 0..15; k <= 10 needed since
  |delta| >= 2); stamps = shift(S, delta) & in-grid(Vh > 0).
  shift(S, a, b) = Gather rows by Mod(ar20 - a, 20) -> And row-valid
  vector (a <= iota <= a+19) -> Gather cols -> And col-valid. All on
  BOOL planes (400 B each); Gather on bool works in ORT.
- Paint: Where(stamps, acc1, Vh); Pad to 30 (fill 0); Equal pal1.

## Gotchas hit
- Stamps must be gated by IN-GRID (Vh > 0): the 20-frame is larger
  than most grids; un-gated stamps painted out-of-grid cells (59/266
  before the fix, 266/266 after).
- ReduceSum keepdims=0 of (10,) yields shape () not (1,) — declare
  value_info accordingly or the scorer's shape merge complains.

## Hidden-set assumptions
- 3 colors, motif always 0, single-cell accent, strictly diagonal
  direction, |dr|=|dc| (probed on all 266; banked makes the same
  family of assumptions).
- k <= 15 copies suffice (|delta| >= 2 on 20-frame max; doubling
  covers 0..15).

## 2026-06-16 u8-demote (27283 -> 24586, +0.104; scratch_task370_u8*.py)
Function-preserving dtype golf, byte-exact 266/266 (gate-verified). NO rule change.
The 27283 net carried its value/output chain and two mask casts in f16; all hold
NON-NEGATIVE small ints, so f16->u8 halves them. Two independent demotes:
- VALUE CASCADE (-1697B): the value plane stores color+1 in {1..10}, out-of-grid 0.
  Cast(t25 f32 -> u8) [t26]; paint Where -> u8 [t196]; Pad output -> u8 [t197, the
  1800B frame -> 900B]; final Equal(t197, palette) palette i5 swapped to u8 [1..10].
  CONSTANT-SPLIT TRICK: i8(=1) and i7(=0) are SHARED with the SIGNED score arithmetic
  (Where(.,i8,i9=-1), Add(t38,i8)) which must stay f16 -> minted u8 copies i8u8/i7u8
  ONLY for the value-plane Equal/Greater; left the f16 originals for the score path.
  Also Cast(t39 accent-value f16 -> u8) for Equal(t26,.) + Where paint.
- MASK CHAIN (-1000B): t41,t43 = Cast(motif/accent bool mask -> f16, 800B each) feed
  only ReduceMax/Reshape/Gather/ArgMax. Demote the casts to u8 AND retype the whole
  downstream 0/1 chain (t44,t45,t47,t48,t52,t53,t55,t56,t60,t64) to u8; ArgMax breaks
  the chain (output always int64). VERIFIED: local ORT HAS u8 ArgMax + u8 Gather +
  u8 ReduceMax kernels (all 266/266 exact).
Score planes t72..t85 are f16-LOCKED (signed: i9=-1, i11=32, i12=2000) -> not demotable.
t25 is f32-LOCKED (Einsum reads the free f32 `input`). Remaining floor ~24586:
1800->900 done; the residual is the f16 score machine + the f32 input-reader plane.
LIKELY FLOORED now for dtype; further cuts need a structurally cheaper c*/delta finder.

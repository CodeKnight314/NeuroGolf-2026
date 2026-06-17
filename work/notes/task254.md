# task254 — tallest/shortest column-bar recolor (cost 7956 -> 4222, +0.63) [claude-derive]

Rule (verified 265/265): fixed 9x9. Each column holds a bottom-anchored bar of color 5 (heights
vary). Output: recolor the TALLEST bar's cells to 1, the SHORTEST (nonzero) bar's cells to 2, and
erase every other bar. Ties handled by Equal-to-extremum: all columns sharing the max height -> 1,
all sharing the min nonzero height -> 2 (no max==min case in the data).

## Construction (N=9, single value plane; height logic in f32 on tiny (1,1,1,9) planes)
- V crop-Einsum -> Vh; m5 = (Vh==5); h[j] = ReduceSum(m5 over rows) (1,1,1,9) f32.
- hmax = ReduceMax(h, axis=col). hmin over nonzero = -ReduceMax(-(h + 1000*(h==0))): the BIG
  offset lifts empty columns out of contention; negate-max-negate gives a min WITHOUT fp16 Min
  (the local-ORT footgun). Compare with hadj (=h+BIG*empty) so empties never equal hmin.
- maxcol = Equal(h,hmax), mincol = Equal(hadj,hmin): per-column (1,1,1,9) masks, broadcast over
  rows. out = m5*maxcol*1 + m5*mincol*2 (paints only the 5-cells of the selected columns).
  value+1, Pad to 30, Equal(palp1).

cost 4222 (params 304, memory 3918) — the 1800B Pad + a few N×N planes; the height vectors are
free (40B). Old 7956 ran on the full 30x30 frame.

## Hidden-set assumptions
Fixed 9x9; color-5 bottom-anchored bars; tallest->1 / shortest-nonzero->2 / rest erased; a strict
tallest≠shortest (held 265/265). arc-gen covers heights and ties.

## Reusable: COLUMN-EXTREMUM SELECT. Reduce a mask to per-column counts h (1,1,1,N), pick max via
ReduceMax + Equal, pick MIN-OVER-NONZERO via -ReduceMax(-(h + BIG*(h==0))) (never use fp16 Min),
then repaint the selected columns by m*colmask broadcast. Companion to task342's column-group
reduce; the BIG-offset min-over-nonzero trick generalizes to "rarest/smallest" selections.

## r145 (claude-derive) u8 value-tail golf 4222 -> 2737 (+0.43), 265/265 exact, gated+adopted
colour-5 cells stamped by row-count extrema. SPINE f32: V=Einsum(input), + the count-extrema
branch h=ReduceSum(m5f32)/hmax/zbig/hadj/Neg-as-min(nhadj/nmin/hmin)/maxc/minc (Neg + ReduceSum
locked). The Neg/ReduceSum branch outputs maxcf/mincf=Cast(...->u8) {0,1} masks. Value tail
Vh=Cast(V f32->u8 DIRECT)/m5f/out1/out2/out2b/outV/Vp1/padded -> u8. m5f32=Cast(m5f u8->f32) still
feeds ReduceSum (u8->f32 cast fine). consts five16/two16/one16/palp1->u8. padded 1800->900 prize.

## r160 (claude-derive) f32->f16 value-chain golf 2737 -> 2479 (+0.099), 265/265 exact, gated+adopted
task10 family: V=Einsum(input) value plane -> u8 mask m5f(==5) -> column-height count-rank picking
max/min. Value/output side ALREADY u8. The f32 mass is the rank chain: m5f32=Cast(m5f u8->f32) 324B
(ReduceSum needs float, no u8 kernel) + h/hmax/zbig/hadj/nhadj/nmin/hmin (small, sentinel 1000).
RECOVER: flip m5f32/zcf to=1->10; retype zero32/big32->f16; F16_VI the rank chain. V stays f32
(->u8 Vh). Equal(h,hmax)+Equal(hadj,hmin) are OWN-REDUCTION equalities (the reduced value equals
itself in any dtype -> exact); sentinel 1000 + all vals <=1000<=2048 f16-exact. maxcf/mincf stay u8.
LESSON: the f16-cousin of the u8 value-tail -- when a count/rank chain forces FLOAT (ReduceSum, no u8
kernel) but the value/output side is u8, the rank chain f16's cleanly (own-reduction Equals are exact).

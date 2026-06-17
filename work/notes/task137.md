# task137 — geometric frame in single colour (31200 -> 15034, +0.73, claude-derive)

Full-frame (variable 20-25 grid in 30x30). 266/266. NOT in canon (original baseline, part of
the verified 400/400 -> baseline computation is hidden-correct; this is a byte-exact replica).

## CORRECTION to prior triage ("nested frames, intricate, floored, SKIP"): that judged
RE-DERIVING the geometry. The win needs NO re-derivation — keep the geometry verbatim and
collapse only the OUTPUT representation. Same lesson as task61/138: a "floored" park usually
measured the rule, not the dtype/one-hot-collapse lever.

## RULE (unchanged): a frame/diamond pattern (coordinate distance geometry: adr/adc =
|row-cr|/|col-cc| normalised by half-extent d; Floor/frac/Less picks the ring) painted in the
grid's single non-zero colour; non-frame in-grid cells = colour 0; out-of-grid = empty.

## BUILD (15034; opset 11) — value-plane collapse of the output tail ONLY
The frame detection (Div/Floor/frac/Less -> frameb bool + ingrid bool + colorOH) is kept
VERBATIM. Only the trailing two Where nodes were the cost:
  OLD: sel = Where(frameb, colorOH, e0vec) -> [1,10,30,30] f16 = **18000B**; output =
       Where(ingrid, sel, zeroS).
  NEW: c = ReduceSum(colorOH*[0..9]) (frame colour value); inner = Where(frameb, c, 0) u8;
       vsent = Where(ingrid, inner, 99) u8 [1,1,30,30]; output = Equal(vsent, [0..9]).
  - nzmask zeros colour0 so colorOH is the single frame colour; e0vec=col0 means non-frame
    in-grid -> background (vsent 0 -> channel 0); zeroS means out-of-grid all-zero (vsent 99
    -> matches no palette entry). SENTINEL 99 = the "output USES colour0" full-frame rule.
  - u8 Where + u8 Equal both work in ORT (opset 11; Equal got u8 at opset 11, ReduceSum/
    ReduceMax keep axes-as-attribute through 12, so the bump 10->11 leaves all old nodes
    intact). The 18000B one-hot collapses to two 900B u8 planes.

## WHY only +0.73 (not more): the remaining ~15K is the frame GEOMETRY — p32 f32 3600 +
inrow/incol f32 1200 (input-coupling ReduceMax/ReduceSum of `input`, forced f32) + ~10 f16
[1,1,30,30] planes doing FRACTIONAL distance math (Div/Floor/frac) which CANNOT go u8
(non-integer). Near the floor for this construction.

## GENERIC LEVER (the tick's theme, see findings.md): a fat one-hot OUTPUT plane assembled
by Where/Concat ([1,10,H,W] f16/f32, 18000/36000B) collapses to ONE small value plane (u8
900B for a 30x30) + Equal(palette)->output, whenever the output is "one colour per cell".
Keep the upstream logic; rebuild only the tail. Sentinel via Where(ingrid, v, 99) when the
output uses colour0; palette = [0..9]. Cousin of task61/82.

## r211 WIN — P2 strip-rebuild of p32 (15034 -> 11734, +0.248, claude-derive)
The "WHY only +0.73 ... p32 f32 3600 forced f32 ... near the floor" claim above was WRONG —
p32 WAS reducible. p32 = ReduceMax(input, axes=[1]) -> [1,1,30,30] f32 (3600B, the single
LARGEST tensor) had exactly ONE consumer: Greater(p32, half32) -> ingrid bool, and ingrid
feeds Where(ingrid, inner, 99) -> vsent. in-grid[h,w] = (max_c input[c,h,w] > 0.5) is true
iff cell (h,w) is inside the grid; because the grid is a top-left GHxGW RECTANGLE,
in-grid[h,w] <=> (row h occupied) AND (col w occupied) EXACTLY for any dims. So:
  OLD: p32 = ReduceMax(input,[1]) [1,1,30,30] f32 (3600B); ingrid = Greater(p32, half32).
  NEW: pr = ReduceMax(input,[1,3]) [1,1,30,1] f32 (120B); pc = ReduceMax(input,[1,2])
       [1,1,1,30] f32 (120B); ingrid = And(Greater(pr,half32), Greater(pc,half32)) (broadcast).
  Drops the 3600B plane for 300B of strips+bool-strips. ingrid [1,1,30,30] bool (900B) is
  UNCHANGED (And output, same shape). Net -3300B. opset 11, NO Einsum, NO opset bump.
- BYTE-IDENTICAL on ALL inputs: pure separable-rectangle identity (occupied rows x occupied
  cols == in-grid region), holds for any rectangular grid -> hidden-safe. t137 is NOT WALL.
- The lesson: a "forced f32 input-coupling ReduceMax" full plane is STILL reducible when its
  consumers only threshold it (Greater) AND the plane is a separable rectangle indicator. The
  remaining 5460B of bool [1,1,30,30] planes (ltr/ge/t1/t2/frameb/ingrid) ARE the frame
  GEOMETRY (fractional distance math) — those genuinely can't separate. inrow/incol f32 1200
  each are the centroid ReduceSum (channel-coupled, not separable). NOW near the floor.

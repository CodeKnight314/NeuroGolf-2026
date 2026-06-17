# task 110 — derive log (2026-06-11)

## Rule (inherited, re-verified 266/266)
Output = perfect (h,w)-periodic tiling; input has 0-holes; (h,w) = lex-
smallest consistent period (h 2..9, w 2..29). KEY DATA FACT verified in
numpy: row/col period selection DECOUPLES — h* = min h with zero same-column
conflicts at lags that are multiples of h; w* independently on columns; the
separable class-fill then matches all 266 expected outputs exactly. (The
joint-lex rule and the decoupled rule agree on this data.)

## What was there before (100347, 13.48 pts)
Gather+Equal+ReduceSum voting across tile phases. Prior pass note: plain
majority voting FAILS (popular colors out-vote correct ones) — the conflict-
gated period SELECTION below is what fixes that.

## New net (34663 fp16 / 43307 f32, 14.55 pts, +1.06) — opset 14, 41 nodes
1. **Self-correlation conflicts**: Conv(input, W=input, pads=[29,0,29,0]) ->
   (1,1,59,1) = per-channel match counts for ALL row lags in ONE op (X and W
   both read the free input — 236 B for the whole spectrum). conflict_s =
   nz(x)nz + x0(x)x0 - input(x)input (pairs both-nonzero, different colors).
   Multiples-of-h class form handles hole-broken transitivity exactly.
2. rowbad = MatMul(multiples-indicator (8,29), conflicts); ok = Equal(.,0);
   lex-min pick = CumSum first-true one-hot; lattice kernel Lrow =
   MatMul(LUT (59,8), pick) — ones at all multiples of h* (lag 0 incl).
3. Separable lattice fill: vr/vrc (value sums), nr/nrc (counts) via Convs
   with the dynamic Lrow/Lcol kernels; class color = Div(masked vrc, nrc).
   Mask = free rowocc/colocc ReduceMax vectors — the periodic fill lights
   out-of-grid cells otherwise. Div exact (color*n / n, small ints).
4. Equal(color, [99,1..9]) writes bool `output` DIRECTLY (free final node).
   palx[0]=99: masked 0 outside grid matches nothing; outputs have no 0s.
5. fp16 fill chain (Cast nz/v/masks/lattice after the f32 front): integer
   sums <= 648 < 2048 = fp16-exact; saves 8.6K. Local ORT byte-exact.

## Generalizable tricks (added to findings)
- Conv(input, W=input) = full autocorrelation spectrum for ~236 B. Any
  periodicity/symmetry detection wants this.
- Period testing in class form = zero conflicts at ALL multiples of p
  (MatMul with a divisibility matrix), immune to hole-broken transitivity.
- Dynamic content-dependent kernels can be SELECTED (LUT MatMul on an
  argmin one-hot), not just computed — bridges "data-dependent parameter"
  tasks into pure tensor ops.

Build: scratch_task110_tile.py (f32; fp16 variant inline in session log).
fp16 SWAP RISK: verify on Kaggle in its own group (LOCAL_UNEVALUABLE
precedent was fp16 Max; this uses fp16 Conv/Div/Mul/Equal — local exact).

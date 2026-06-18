# task356 — single-color "between-extremes" fill (cost 5001 -> 3961, +0.233 r-pending claude-derive). 266/266.

## r-tick SUB+CAST→GREATER FUSE — 3961 → 3161 (+0.2256) [claude-derive] `scratch_task356_subfuse.py`
The four `*_strict_f = Sub(cumsum, ch8_h)` f16 [1,1,10,10] planes (200B each) were consumed ONLY by
`Cast→bool` (= "strict count != 0"). Since the cumsum minus self is integer ≥0, `!=0 ⟺ >0 ⟺
Greater(cumsum, self)`. FUSED each Sub+Cast into ONE Greater:
  has_left=Greater(left_cum,ch8_h); has_right=Greater(row_total,left_cum);
  has_top=Greater(top_cum,ch8_h);  has_bottom=Greater(col_total,top_cum).
Eliminates 4 f16 planes (800B) with NO replacement plane (left_cum/top_cum/row_total/col_total stay
f16 CumSum/ReduceSum outputs, read directly). 266/266 exact, hidden-safe (pure algebraic identity).
GENERAL LEVER: `Cast(Sub(a,b) → bool)` ≡ `NotEqual(a,b)`, and for a≥b counts ≡ `Greater(a,b)` —
drops the intermediate difference plane. Same for `Cast(x→bool)` after any subtract-to-test-nonzero.

FIXED 10x10 grid. Rule: for color 8 (the only active channel), fill every cell that sits
*between* two color-8 cells in its row OR its column (strict prefix-count both directions).
Construction: ch8_f = Slice(input, ch8) -> CumSum left/top (prefix counts) + ReduceSum row/col
totals -> strict = cum - self -> has_* = Cast-to-bool(strict != 0) -> between = AND(has_left,
has_right) / AND(has_top,has_bottom) -> Or with original mask -> 10-ch one-hot -> Pad to 30.

## THE WIN: f32->f16 count-chain demotion, UNLOCKED BY OPSET 13->14 BUMP.
All f32 planes are CumSum/ReduceSum/Sub of a {0,1} mask -> integer counts 0..10, EXACT in f16
(<=2048), and the only consumers are Cast-to-bool (!=0) tests -> NO large-value equality ->
f16 is byte-identical and hidden-safe. Demote the 8 count planes (left_cum/top_cum/4x strict/
2x total) f32->f16 (400->200 each) + insert ONE ch8_h = Cast(ch8_f->f16) feeding the CumSum/
ReduceSum/Sub spine. ch8_f stays f32 (Slice output = input-reader floor, also feeds mask8 bool).
Saves 1040B.

## THE TRAP (why a prior tick recorded this DRY): f16 CumSum is REJECTED at opset 13 in this
local ORT ("Type 'tensor(float16)' of input parameter (CumSum) is invalid") but WORKS at opset 14
(probe-confirmed for opset 14/16/18). The net was opset 13. FIX = bump the default-domain opset
13->14 in build() (all other ops Slice/ReduceSum/Pad/Cast/And/Or/Not/Concat stable across the
bump; grader bans op NAMES not opset versions and opset 14 is probe-verified accepted). ir_version
8 kept. The prior scratch_task356_f16.py had the exact demotion but failed on the opset-13 CumSum
kernel gap and was abandoned.

builder: scratch_task356_f16.py. Hidden-safe (dtype-only, byte-exact replica, fixed grid).

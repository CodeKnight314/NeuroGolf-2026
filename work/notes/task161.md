# task161 — partial f16 morphology TAIL around a CumSum island (21508 → 15889, +0.303)
## r189 F16→U8 DEMOTE (lever L): 15889→13408, +0.170 BANKED. The remaining f16 (off the CumSum
## island) is small ints; 1 Max + 1 Min → Where(Greater)/Where(Less). Var-grid but dtype-only =>
## function-identical, hidden-safe (KEPT Kaggle r189). Tool /tmp/u8_demote.py. See findings lever (L).

266/266 byte-exact. `scratch_task161_f16tail.py`. f16_whole.py REFUSES (CumSum present), but a
hand partial-f16 works because the F16_BLOCK op is OFF the value path.

## Structure (an r162 one-hot-collapse win at 21508)
Three tensor families:
- **Input-coupling head** (t22-t27, 7200B): Slice/MatMul of the free f32 `input` → f32-LOCKED
  (casting adds a plane off the uncastable f32 input). LEFT f32.
- **Tiny score/index chain** (t29/t33-t46, ≤40B each) + **2 CumSum edge strips** (t8/t9/t10/t14,
  ≤120B): t36/t38/t44 reach a **10000 "absent-color" sentinel (>2048 = f16-UNSAFE)** and feed an
  own-reduction `Equal(t44,ReduceMin(t44))` argmin. All TINY → LEFT f32 (negligible, zero risk).
  f16 also has NO CumSum kernel, so the strips must stay f32 regardless.
- **Morphology tail** (t62/t63/t64/t65/t65_p, 11600B): downstream of SMALL inputs (t58-61 ≤100B),
  values 0..100 ints → f16-EXACT. **f16'd** → save ~5800B.

## The build
Retype {t62,t63,t64,t65,t65_p} value_info → f16; insert 4 boundary `Cast(t58/t59/t60/t61→f16)`;
split 3 dual-use consts to f16 copies (i0 [also feeds f32 t43], i_cval100 [Pad cval], i66
[output palette]). Output Equal(f16 value, f16 palette) → bool, exact on small ints.

## Lever (NEW, recorded in findings): f16-TAIL AROUND AN UNSAFE/CumSum ISLAND
A blk=Y net (has Div/CumSum/etc, so f16_whole + scan_f16 PARK it) is STILL f16-able when (1) the
F16_BLOCK op sits OFF the value/output path and (2) the f16-UNSAFE tensors (>2048, fractional) are
TINY — keep those + the block island f32 at negligible cost, f16 the big downstream value mass with
boundary casts. range_probe + a producer/consumer trace of the output-writer chain BEFORE building.
Hidden-safe: dtype-only replica, function identical on all inputs.

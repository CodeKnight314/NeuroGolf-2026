# task046 — sequence/template matcher (WALL task)

Construction (preserved, do NOT re-derive): Conv detects 5-column positions; MatMul+Abs+Less
compute offsets; Pad+Slice+Where layers composite left/right non-5 regions into the output.
Operates ENTIRELY in {0,1} one-hot space.

## r168 WIN — u8 ISLAND-A (31506 → 25049, +0.2293, claude-derive). 267/267 exact.
`scratch_task046_u8mask.py`. Dtype-only replica; function-preserving ⇒ wall-safe.

The no-u8-kernel LOCKS (Conv v40, MatMul v60/61/97/104, Abs ×6, ReduceSum v105, ReduceMin v57)
form an INTERLEAVED f16 distance core that stays f16. ONE structurally-{0,1} sub-block is
hidden-safe u8-able:
- **ISLAND A** = the color/index chain v41..v96 (Gather input channels → MaxPool → Mul →
  Sum → Pad/Slice → Where). Pure one-hot index logic ⇒ small-int by construction on ANY input
  (not a data-dependent observation) ⇒ hidden-safe. Converted to u8.
- Boundaries: SPLIT input casts v38__h16/v39__h16 (add v38__u8/v39__u8; Conv + distance chain
  keep the f16 copies); ONE Cast(v96→f16)=v96__hf feeds MatMul v104 (the f16 core resumes
  unchanged); _boolmask_where_zero dual-use → add _bwz_u8 for the island Wheres.
- Sum is float-only ⇒ rewrote Sum(2) v44 → Add and Sum(5) v96 → 4 chained Adds (partial sums
  small: the 5 Where selections are mutually exclusive).

**ISLAND B DROPPED (hidden-risk):** the output value chain v104/v106→v107..v113 casts a MatMul
output (v104) and a ReduceSum/Transpose output (v106) to u8. Their integer-valuedness is
DATA-dependent (range_probe saw {0,1} only on the examples), NOT structural — on a WALL task
that is exactly the overfit trap. Left f16. (Would have added ~+0.05 at unacceptable hidden-risk.)

## opset 10 → 14 migration (the real obstacle; reusable recipe)
Net was opset 10; u8 Add/Mul/MaxPool need ≥14. Used `onnx.version_converter.convert_version(m,14)`
to handle Pad attr→input and ReduceSum axes→input automatically. FOOTGUN: the converter emits each
Pad's `value` attr as a **float32 `constant_value` Constant node** even when the Pad data is
float16 → "Type parameter (T) of Pad bound to float16 and float" load error. FIX: after convert,
rewrite each Pad's cval Constant `value` tensor to the Pad's data dtype (f16 for core/output Pads
v48/v51/output; u8 for island-A Pads v63/v70/v82/v89). With that, the converted graph loads + runs.

## Hidden-set assumptions
- Island A is structural {0,1}/small-int one-hot logic ⇒ holds on all inputs. The f16 distance
  core is byte-identical to the prior net. No range-dependent casts retained ⇒ wall-safe.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 25024→21921 (+0.132 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 10).
- ops: Slicex9, Greaterx9, Subx8, Lessx8, Divx8, Modx8, Mulx7, Padx7, Absx6, Wherex6
- working mem by dtype: f16:13588B, i32:3840B, f32:2160B, bool:1444B
- dominant tensor: window_f32 [1, 9, 3, 20] f32 (2160B)
- optimization landed on: low-precision f16 planes; works on ~16x16 crop, Pad to 30 (output-free); reduced-channel intermediate C=9; Einsum/Conv value-plane collapse; reduction-based feature extraction

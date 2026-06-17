# Shared techniques (session 2026-06-10) — append below, one dated bullet each

Start from `harness/playbook.md` (the bible: separable row⊗col outputs, MatMul
contractions, gather-to-small-K crops, fp16 interiors, variable-size output masks).
This file holds THIS session's incremental discoveries.

## Cost accounting subtleties (verified in lab/scorer.py)
- memory counts EVERY named intermediate at its max(static, profiler-observed) shape —
  dynamic shapes are banned outright (dim_param/dim_value<=0 → unmeasurable → reject).
- Initializers count ONCE in params regardless of fan-out. Reuse one zero/one/arange
  constant everywhere.
- Constant NODES count like initializers (params) but their output is ALSO an
  intermediate tensor (memory!) — prefer initializers.
- A Cast/Identity that feeds `output` directly is free memory-wise; chain interior
  fp16 → final fp32 Cast into `output`.
- bool tensors itemsize 1: Greater/Less/Or/And output bool = 900 B per (1,1,30,30)
  vs 3600 fp32. Cast to float only at the end (or Mul by float to fuse cast).

## Local environment
- onnxruntime 1.23.2 / onnx 1.21 / numpy 2.4.6, macOS. fp16 Max/Min(opset12/13)
  NOT implemented locally (fine on Kaggle, but we can't verify → don't use).
- Full local eval (gate check/adopt) ≈ 1–3 s/net; cost-only ≈ 0.05 s.

## Verified-this-session
- (2026-06-10) Baseline canon = 6352.91 Kaggle-verified; per-task costs in work/costs.json.
- (2026-06-10) Public-kernel blends recover most of yesterday's lost +6: tasks 004, 034,
  064, 157(galaxy), 191(octavio), 201, 251 had cheaper exact public nets. See
  work/blend_winners.json after sweep.

## Miner intel (2026-06-10, from public kernel sources) — HIGH VALUE
- **CC-LABELING IS FEASIBLE in opset-10** (playbook's "infeasible" list is WRONG on this):
  labels = Neg(iterate k× [MaxPool(3x3, strides=1, pads=[1,1,1,1]) → Where(mask, pooled, -999)]
  over Where(mask, -arange(900).reshape(1,1,30,30), -999)). k≈10 covers ARC components; fp16
  ~3.6KB/iter. MaxPool pads fill -inf — replaces explicit Pad. (octavio, grader-accepted.)
  Where is opset-9 → legal at opset 10!
- **K-component enumeration without Unique**: repeat [ReduceMin → mask=Less(Abs(labels−c),0.5)
  → suppress with +BIG]; per-component counts via ReduceSum. (octavio task277.)
- **One-op directional smear/ray-fill**: MaxPool(kernel=[h,1], pads=[h-1,0,0,0], strides=1)
  = downward ray for ALL channels in ONE intermediate (≈5-7× cheaper than log-shift Or-chains).
- **Conv group=G**: weight params ÷ G (10→10 1×3 conv: 310→160 at G=2; 40 at G=10 depthwise).
  Interacting colors must share a contiguous 10/G channel block.
- **Chained Add×k → one variadic Sum**: saves (k−2)×36000 B.
- **Bool-reduction narrowing**: Cast bool→u8 + ReduceMax instead of Cast→fp32 + ReduceSum +
  Greater (4× smaller intermediate) — u8/bool tensors are 1 B/elem.
- **Axis-broadcast initializer compression**: any initializer constant along an axis → squeeze
  that axis to 1 and let broadcasting restore it (e.g. (1,10,30,30) row-pattern → (1,1,30,1)).
- task364 rule (hidden-set-VALIDATED): per 4-conn color-3 component: ≥3 endpoints→color2,
  elif ≥2 turns→color6, else→color1 (endpoint: exactly 1 same-color 4-neighbor; turn: exactly
  1 horiz AND 1 vert neighbor). Neighbor counts via 4 Pad+Slice shifts.
- DANGER: rewrites that INJECT op types absent from the original graph have zeroed out on the
  grader before (task158 Or-tree case). New-construction nets: fine. Surgical rewrites: only
  remove/narrow, don't add exotic ops.
- task158: NEVER scalar-compress (multiple independent sources confirm hidden-set failure).
- **OPSET ≤14 CONFIRMED LEGAL (Kaggle probe 2026-06-10, ref 53551904)**: an opset-14 net using
  GreaterOrEqual+Where scored normally (6342.20 == exact prediction). New-construction nets may
  use opset 11-14 ops: float Equal (11), GreaterOrEqual/LessOrEqual (12), CumSum (11) — gravity/
  prefix fills!, ScatterND (11) — stamping, Pad-11 (dynamic pads INPUT), Clip-11 (tensor min/max),
  Resize-11, GatherND (11), Trilu (14) — triangular masks, Squeeze/Unsqueeze-13 (axes as input).
  Excluded ops stay banned (Loop/Scan/NonZero/Unique/Compress/Sequence*). Local ORT runs all
  these fine (gate verifies normally). Set opset_imports=[make_opsetid('',14)], ir_version 10.
  (Reportedly even opset 17 works — octavio's bundle — but stick to ≤14, it's probe-confirmed.)

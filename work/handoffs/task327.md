# Handoff — task327

solved: False

## Synthesis
## Task 327: 3x3 → 6x6 diagonal-shift max overlay

### Rule (VERIFIED CORRECT on all 265 examples via check_rule)
For a 3×3 input grid, the 6×6 output is: output[r,c] = max(input[r-k, c-k]) over all valid k (0 ≤ k ≤ min(r,c), r-k < 3, c-k < 3). Equivalently: three copies of the 3×3 grid are placed at diagonal offsets (0,0), (1,1), (2,2) onto a 6×6 canvas, and each output cell is the element-wise max. In one-hot encoding, element-wise Max on the 10 channels works correctly because each cell has at most one nonzero channel.

### What I tried
1. **check_rule** with the diagonal-max rule: ✅ 265/265 correct.
2. **Spec with 3 Pad nodes + variadic Max + output Pad**: compiles but gives WRONG output (values 10, 11 which are invalid colors; wrong grid size after decoding). The numpy simulation of the EXACT same logic gives correct results. The bug is in the spec→ONNX compilation, NOT the rule.
3. **Direct onnx.helper construction** (Pad with pads as INPUT tensor, not attribute) hit a make_model API error and wasn't completed.

### Root cause of compilation failure
The spec uses Pad with `pads` as an ATTRIBUTE (opset-10 Pad-2 style), which the spec compiler should handle. But the output is garbled, suggesting the pads aren't being applied correctly OR the variadic Max with 3 inputs is broken. The compile_score showed cost=6132 (cheaper than 7538!) but outputs were wrong.

### Concrete next steps
1. **Fix the Max node**: try sequential `Max(Max(p0, p1), p2)` instead of variadic `Max(p0, p1, p2)` — the spec compiler may not support variadic Max correctly.
2. **Or try ConvTranspose approach**: encode the 3 shifts as a depthwise conv. For each channel c, create a 6×6 kernel with 1s at positions (0,0), (1,1), (2,2) and use ConvTranspose with stride=1 on the padded 3×3 input.
3. **Or build ONNX directly** via `onnx.helper` in run_python, using Pad-11 with pads as an INPUT tensor (not attribute), then evaluate with `lab.scorer.evaluate`. The spec compiler path seems buggy for this construction.
4. **Key constraint**: the output must be (1,10,30,30) — Pad the 6×6 result to 30×30 as the final step before output.

The graph structure should be: `Slice(in, 3x3) → 3x Pad(shifts) → Max(Max(a,b),c) → Pad(to 30x30) → output`. Cost should beat 7538 (was 6132 when it compiled, just wrong output).

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": {"right": 0, "wrong": 4}, "arc_gen": {"right": 0, "wrong": 261}, "error": "Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Max, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in dimension 2: (6) vs (30)\n"}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Max, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in dimension 2: (6) vs (30)

- 2. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Pad, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in dimension 1: (34) vs (10)

- 3. compile_score: ready=False cost=6132 err=None
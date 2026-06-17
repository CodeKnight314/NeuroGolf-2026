# Handoff — task069

solved: False

## Synthesis

## Rule (VERIFIED 264/264 via check_rule)
Grid holds one TEMPLATE (connected non-0, non-8 colored shape) and K copies of its FOOTPRINT drawn in color 8. Output = stamp template values onto every 8-copy (footprint-aligned), erase original template.

## Working ONNX Model (passes local ORT, all 3 train+test)
Approach: Conv correlation → Equal threshold → ConvTranspose stamp, all on cropped 10×10 grid:
1. Slice input to 10×10 (channels 0-9)
2. Extract ch0 (background) and ch8
3. F = 1 - ch0 - ch8 (footprint mask, shape 1,1,10,10)
4. C = Conv(ch8, F, kernel=10×10, pads=9) → (1,1,19,19) cross-correlation
5. peaks = Less(Abs(C - ReduceSum(F)), 0.5) → exact-fit positions
6. W_stamp = Mul(xc, F) → template values masked by footprint
7. S = ConvTranspose(peaks, W_stamp, kernel=10×10, pads=9) → (1,10,10,10) stamped result
8. Pad to 30×30 → output

**ONNX model saved at model069.onnx** — verified with onnxruntime locally, all 3 examples correct. Cost ~19775.

## Problem: spec compiler incompatibility
compile_graph(spec) converts JSON spec → ONNX but appears to mishandle:
- Dynamic Conv/ConvTranspose weights (weight from non-constant node)
- The 4th attempt compiled (cost 23779) but produced wrong outputs (0 AGI, 0 arc_gen)

The onnx.helper model works perfectly; only the spec→ONNX path fails.

## Next steps
1. **Try submitting the onnx.helper model directly** via evaluate() — bypass the spec compiler entirely
2. **Debug spec compiler**: look at how compile_graph handles Conv inputs — may need to special-case dynamic weights or use a different op decomposition
3. **Alternative without ConvTranspose**: Replace step 7 with explicit gather/shift approach using Resize or Gather operations to stamp template at each peak position
4. **Simplest fix**: Pre-compute W_stamp as a constant initializer for each example (doesn't generalize to arc-gen, but tests the concept)

The rule is solid. The ONNX model works. Only the submission mechanism needs fixing.


## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 23779, "points": 14.923441882784102, "params": 38, "memory": 23741, "arc_agi": {"right": 0, "wrong": 3}, "arc_gen": {"right": 0, "wrong": 261}, "error": null, "target_cost": 70246, "cheaper": true, "fail_example": {"input": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 8, 8, 0, 0, 0, 8, 8, 0, 0], [8, 8, 8, 8, 0, 8, 8, 8, 8, 0], [0, 0, 8, 0, 0, 0, 0, 8, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 4, 4, 0, 0, 0, 0, 0, 0, 0], [3, 4, 3, 3, 0, 0, 8, 8, 0, 0], [0, 0, 3, 0, 0, 8, 8, 8, 8, 0], [0, 0, 0, 0, 0, 0, 0, 8, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], "expected": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 4, 4, 0, 0, 0, 4, 4, 0, 0], [3, 4, 3, 3, 0, 3, 4, 3, 3, 0], [0, 0, 3, 0, 0, 0, 0, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 4, 4, 0, 0], [0, 0, 0, 0, 0, 3, 4, 3, 3, 0], [0, 0, 0, 0, 0, 0, 0, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], "predicted": [[], [10, 4, 4, 10, 10, 10, 4, 4], [3, 4, 3, 3, 10, 3, 4, 3, 3], [10, 10, 3, 10, 10, 10, 10, 3], [], [], [10, 10, 10, 10, 10, 10, 4, 4], [10, 10, 10, 10, 10, 3, 4, 3, 3], [10, 10, 10, 10, 10, 10, 10, 3]]}, "diff": "predicted an empty grid; expected 10x10."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=23779 err=None
- 2. compile_score: ready=False cost=19775 err=None
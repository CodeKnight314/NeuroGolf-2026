# Handoff — task175

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_10) Op (Slice) [ShapeInferenceError] Input axes has incorrect length", "hint": "opset-10 Slice takes starts/ends/axes/steps as INT64 INPUTS, not attributes. See op_help('Slice')."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_10) Op (Slice) [ShapeInferenceError] Input axes has incorrect length
- 2. compile_score: ready=False cost=None err=Constant 'B' expects 900 value(s) for dims [1, 1, 30, 30], got 1.
- 3. compile_score: ready=False cost=142388 err=None
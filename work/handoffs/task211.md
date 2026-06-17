# Handoff — task211

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 6253, "points": 16.2591833724327, "params": 13, "memory": 6240, "arc_agi": {"right": 4, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 1521, "cheaper": false, "note": "correct but NOT cheaper than the current 1521 (yours 6253). In optimize mode a solution is only accepted if cost < 1521. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Gather, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in dimension 2: (9) vs (30)

- 2. compile_score: ready=True cost=6253 err=None
- 3. compile_score: ready=True cost=2185 err=None
- 4. compile_score: ready=True cost=3415 err=None
- 5. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type (tensor(float)) of output arg (output) of node (output) does not match expected type (tensor(float16)).
- 6. compile_score: ready=True cost=19345 err=None
- 7. compile_score: ready=True cost=2785 err=None
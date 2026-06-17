# Handoff — task281

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(int64) and tensor(float) in node (safe_name_73)."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Graph must have exactly one Output node (found 0).
- 2. compile_score: ready=False cost=None err=Output node must have exactly one input.
- 3. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(int64) and tensor(float) in node (safe_name_73).
- 4. compile_score: ready=False cost=None err=Node 'bhr' references unknown node 'x2d'.
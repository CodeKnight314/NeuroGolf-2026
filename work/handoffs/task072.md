# Handoff — task072

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 1884, "points": 17.45884754486369, "params": 84, "memory": 1800, "arc_agi": {"right": 6, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 1309, "cheaper": false, "note": "correct but NOT cheaper than the current 1309 (yours 1884). In optimize mode a solution is only accepted if cost < 1309. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, ("output", Pad, "", -1) : ("safe_name_11": tensor(float),"safe_name_6": tensor(int64),"safe_name_7": tensor(float),) -> ("output": tensor(float),) , Error Node(output) with schema(::Pad:2) has input size 3 not in range [min=1, max=1].
- 3. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Pad, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in dimension 2: (6) vs (30)

- 4. compile_score: ready=False cost=504 err=None
- 5. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Pad, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in dimension 1: (34) vs (10)

- 6. compile_score: ready=True cost=1884 err=None
- 7. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Concat, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in dimension 2: (6) vs (30)

- 8. compile_score: ready=False cost=None err=Constant 'one_f' has unknown dtype 'FLOAT16'.
- 9. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type (tensor(float)) of output arg (output) of node (output) does not match expected type (tensor(float16)).
- 10. compile_score: ready=True cost=19219 err=None
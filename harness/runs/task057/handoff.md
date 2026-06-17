# Handoff — task057

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": {"right": 0, "wrong": 4}, "arc_gen": {"right": 0, "wrong": 261}, "error": "Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Concat, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in dimension 2: (3) vs (30)\n"}

## Attempt trail (verifier results)
- 1. compile_score: ready=None cost=None err=tool compile_score raised: [Errno 2] No such file or directory: '/root/run/spec.json'
- 2. compile_score: ready=False cost=None err=Graph must have exactly one Output node (found 0).
- 3. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Concat, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in dimension 2: (3) vs (30)

- 4. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, ("output", Pad, "", -1) : ("safe_name_22": tensor(float),"safe_name_8": tensor(int64),) -> ("output": tensor(float),) , Error Node(output) with schema(::Pad:2) has input size 2 not in range [min=1, max=1].
- 5. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Pad, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in dimension 1: (37) vs (10)

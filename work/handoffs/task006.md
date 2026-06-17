# Handoff — task006

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, (\"output\", Pad, \"\", -1) : (\"safe_name_13\": tensor(float),\"safe_name_7\": tensor(int64),) -> (\"output\": tensor(float),) , Error Node(output) with schema(::Pad:2) has input size 2 not in range [min=1, max=1].", "hint": "The graph failed ONNX validation. Check each op's exact opset-10 input/attribute layout with op_help('<Op>') \u2014 a common cause is passing as an attribute something opset-10 wants as an input."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, ("output", Pad, "", -1) : ("safe_name_13": tensor(float),"safe_name_7": tensor(int64),) -> ("output": tensor(float),) , Error Node(output) with schema(::Pad:2) has input size 2 not in range [min=1, max=1].
- 2. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Pad, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in dimension 1: (37) vs (10)

- 3. compile_score: ready=False cost=1210 err=None
- 4. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Pad, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in dimension 2: (57) vs (30)

- 5. compile_score: ready=False cost=4450 err=None
- 6. compile_score: ready=False cost=None err=Node id 'output' is reserved.
# Handoff — task217

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, (\"safe_name_18\", Pad, \"\", -1) : (\"safe_name_17\": tensor(float),\"safe_name_7\": tensor(int64),) -> (\"safe_name_18\",) , Error Node(safe_name_18) with schema(::Pad:2) has input size 2 not in range [min=1, max=1].", "hint": "The graph failed ONNX validation. Check each op's exact opset-10 input/attribute layout with op_help('<Op>') \u2014 a common cause is passing as an attribute something opset-10 wants as an input."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, ("safe_name_18", Pad, "", -1) : ("safe_name_17": tensor(float),"safe_name_7": tensor(int64),) -> ("safe_name_18",) , Error Node(safe_name_18) with schema(::Pad:2) has input size 2 not in range [min=1, max=1].
- 2. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_21) Op (Sub) [ShapeInferenceError] Incompatible dimensions
- 3. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_20) Op (Sub) [ShapeInferenceError] Incompatible dimensions
- 4. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_22) Op (Mul) [ShapeInferenceError] Incompatible dimensions
- 5. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_23) Op (Mul) [ShapeInferenceError] Incompatible dimensions
- 6. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_26) Op (Mul) [ShapeInferenceError] Incompatible dimensions
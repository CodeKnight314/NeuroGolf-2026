# Handoff — task387

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_17) Op (Slice) [ShapeInferenceError] Input axes has incorrect length", "hint": "opset-10 Slice takes starts/ends/axes/steps as INT64 INPUTS, not attributes. See op_help('Slice')."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Graph must have exactly one Output node (found 0).
- 2. compile_score: ready=False cost=None err=Output node must have exactly one input.
- 3. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_17) Op (Slice) [ShapeInferenceError] Input axes has incorrect length
- 4. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, ("safe_name_18", ReduceSum, "", -1) : ("safe_name_17": tensor(float),"safe_name_10": tensor(int64),) -> ("safe_name_18",) , Error Node(safe_name_18) with schema(::ReduceSum:1) has input size 2 not in range [min=1, max=1].
- 5. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type parameter (T) of Optype (Sub) bound to different types (tensor(int64) and tensor(float) in node (safe_name_83).
- 6. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_27) Op (Mul) [ShapeInferenceError] Incompatible dimensions
- 7. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(int64)' of input parameter (safe_name_131) of operator (And) in node (safe_name_132) is invalid.
- 8. compile_score: ready=False cost=None err=Node 'ptv' references unknown node 'dfsve'.
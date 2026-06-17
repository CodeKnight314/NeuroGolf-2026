# Handoff — task316

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 16690, "points": 15.277434983344119, "params": 1558, "memory": 15132, "arc_agi": {"right": 4, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 3902, "cheaper": false, "note": "correct but NOT cheaper than the current 3902 (yours 16690). In optimize mode a solution is only accepted if cost < 3902. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=unhashable type: 'dict'
- 2. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (output) Op (Pad) [ShapeInferenceError] Attribute pads has incorrect length
- 3. compile_score: ready=True cost=16690 err=None
- 4. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 5. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(float)' of input parameter (safe_name_22) of operator (Equal) in node (safe_name_55) is invalid.
- 6. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, ("output", Pad, "", -1) : ("safe_name_84": tensor(float),"safe_name_6": tensor(int64),"safe_name_3": tensor(float),) -> ("output": tensor(float),) , Error Node(output) with schema(::Pad:2) has input size 3 not in range [min=1, max=1].
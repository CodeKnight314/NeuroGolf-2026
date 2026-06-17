# Handoff — task245

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 39786, "points": 14.408729629403078, "params": 990, "memory": 38796, "arc_agi": {"right": 5, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 26588, "cheaper": false, "note": "correct but NOT cheaper than the current 26588 (yours 39786). In optimize mode a solution is only accepted if cost < 26588. Cut more.", "accepted": false}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=None err=unhashable type: 'dict'
- 3. compile_score: ready=False cost=None err=Graph must have exactly one Input node (found 0).
- 4. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, ("safe_name_54", Clip, "", -1) : ("safe_name_53": tensor(float),"safe_name_2": tensor(float),"safe_name_5": tensor(float),) -> ("safe_name_54",) , Error Node(safe_name_54) with schema(::Clip:6) has input size 3 not in range [min=1, max=1].
- 5. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type parameter (T) of Optype (Sub) bound to different types (tensor(float) and tensor(int64) in node (safe_name_50).
- 6. compile_score: ready=False cost=24724 err=None
- 7. compile_score: ready=False cost=32589 err=None
- 8. submit: ready=True cost=39786 err=None
# Handoff — task374

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 0.5468
- best score: {"ready": false, "cost": 104670, "points": 13.44143217715107, "params": 922, "memory": 103748, "arc_agi": {"right": 5, "wrong": 0}, "arc_gen": {"right": 141, "wrong": 121}, "error": null, "target_cost": 13041, "cheaper": false, "fail_example": {"input": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 5, 0], [0, 0, 0, 0, 0, 0, 0, 0, 5, 0], [0, 0, 0, 0, 0, 0, 0, 0, 5, 0], [0, 0, 0, 0, 0, 0, 0, 0, 5, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 5, 5, 5, 5, 5, 5, 5, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 5, 5, 5, 5, 5]], "expected": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 2, 0], [0, 0, 0, 0, 0, 0, 0, 0, 2, 0], [0, 0, 0, 0, 0, 0, 0, 0, 2, 0], [0, 0, 0, 0, 0, 0, 0, 0, 2, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 4, 4, 4, 4, 4]], "predicted": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 4, 0], [0, 0, 0, 0, 0, 0, 0, 0, 4, 0], [0, 0, 0, 0, 0, 0, 0, 0, 4, 0], [0, 0, 0, 0, 0, 0, 0, 0, 4, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 11, 11, 11, 0, 0], [0, 0, 0, 0, 0, 4, 4, 4, 4, 4]]}, "diff": "cell(1,8) expected 2, got 4; cell(2,8) expected 2, got 4; cell(3,8) expected 2, got 4; cell(4,8) expected 2, got 4; cell(8,5) expected 0, got 11 (too many: >1 channel >0); ...7 cells differ in the overlapping region"}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Graph must have exactly one Output node (found 0).
- 2. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(bool)' of input parameter (safe_name_17) of operator (Mul) in node (safe_name_19) is invalid.
- 3. compile_score: ready=False cost=89369 err=None
- 4. compile_score: ready=False cost=104670 err=None
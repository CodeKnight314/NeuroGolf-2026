# Handoff — task049

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 0.0112
- best score: {"ready": false, "cost": 7849, "points": 16.031858585873188, "params": 149, "memory": 7700, "arc_agi": {"right": 0, "wrong": 6}, "arc_gen": {"right": 3, "wrong": 259}, "error": null, "target_cost": 8704, "cheaper": true, "fail_example": {"input": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1, 1, 1, 0, 4, 4, 4, 4, 4, 4, 4, 4, 0], [0, 0, 1, 1, 1, 1, 1, 1, 0, 4, 4, 4, 4, 4, 4, 4, 4, 0], [0, 0, 1, 1, 1, 1, 1, 1, 0, 4, 4, 4, 4, 4, 4, 4, 4, 0], [0, 0, 1, 1, 1, 1, 1, 1, 0, 4, 4, 4, 4, 4, 4, 4, 4, 0], [0, 0, 1, 1, 1, 1, 1, 1, 0, 4, 4, 4, 4, 4, 4, 4, 4, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4, 0], [0, 0, 0, 0, 0, 0, 0, 6, 6, 6, 4, 4, 4, 4, 4, 4, 4, 0], [0, 0, 0, 0, 0, 0, 0, 6, 6, 6, 4, 4, 4, 4, 4, 4, 4, 0], [0, 0, 0, 0, 0, 0, 0, 6, 6, 6, 4, 4, 4, 4, 4, 4, 4, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4, 0], [0, 0, 3, 3, 3, 3, 3, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4, 0], [0, 0, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], "expected": [[6, 6, 6], [6, 6, 6], [6, 6, 6]], "predicted": [[], [], [], [], [], [], [], [], [], [10, 10, 10, 10, 10, 10, 10, 6, 6, 6], [10, 10, 10, 10, 10, 10, 10, 6, 6, 6], [10, 10, 10, 10, 10, 10, 10, 6, 6, 6]]}, "diff": "predicted an empty grid; expected 3x3."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, ("safe_name_28", Reshape, "", -1) : ("safe_name_12": tensor(int64),) -> ("safe_name_28",) , Error Node(safe_name_28) with schema(::Reshape:5) has input size 1 not in range [min=2, max=2].
- 2. compile_score: ready=False cost=7798 err=None
- 3. compile_score: ready=False cost=7849 err=None
# Handoff — task296

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 3717, "points": 16.779327829702748, "params": 81, "memory": 3636, "arc_agi": {"right": 6, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 2947, "cheaper": false, "note": "correct but NOT cheaper than the current 2947 (yours 3717). In optimize mode a solution is only accepted if cost < 2947. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, ("output", Pad, "", -1) : ("safe_name_22": tensor(float),"safe_name_16": tensor(int64),) -> ("output": tensor(float),) , Error Node(output) with schema(::Pad:2) has input size 2 not in range [min=1, max=1].
- 2. compile_score: ready=False cost=2944 err=None
- 3. compile_score: ready=True cost=3717 err=None
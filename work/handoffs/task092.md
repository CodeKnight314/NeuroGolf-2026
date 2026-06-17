# Handoff — task092

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 367051, "points": 12.18674391804032, "params": 211, "memory": 366840, "arc_agi": {"right": 3, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 46141, "cheaper": false, "note": "correct but NOT cheaper than the current 46141 (yours 367051). In optimize mode a solution is only accepted if cost < 46141. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Concat, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in dimension 0: (0) vs (1)

- 2. compile_score: ready=False cost=None err=Node 'nmx1' references unknown node 'gwm1'.
- 3. compile_score: ready=True cost=367051 err=None
- 4. compile_score: ready=True cost=360572 err=None
- 5. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(float)' of input parameter (safe_name_40) of operator (And) in node (safe_name_50) is invalid.
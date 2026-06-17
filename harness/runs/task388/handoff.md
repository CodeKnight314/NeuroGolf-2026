# Handoff — task388

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 120893, "points": 13.29733886416349, "params": 1823, "memory": 119070, "arc_agi": {"right": 0, "wrong": 4}, "arc_gen": {"right": 0, "wrong": 262}, "error": null, "target_cost": 6468, "cheaper": false, "fail_example": {"input": [[0, 0, 3, 0], [0, 0, 0, 0], [0, 0, 0, 3], [3, 0, 0, 0]], "expected": [[8, 0, 3, 8, 8, 0, 3, 8], [8, 0, 8, 8, 8, 0, 8, 8], [8, 0, 8, 3, 8, 0, 8, 3], [3, 0, 8, 8, 3, 0, 8, 8], [8, 0, 3, 8, 8, 0, 3, 8], [8, 0, 8, 8, 8, 0, 8, 8], [8, 0, 8, 3, 8, 0, 8, 3], [3, 0, 8, 8, 3, 0, 8, 8]], "predicted": [[8, 8, 8, 8, 3, 3, 8, 8], [8, 8, 8, 8, 3, 3, 8, 8], [8, 8, 8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8, 3, 3], [8, 8, 8, 8, 8, 8, 3, 3], [3, 3, 8, 8, 8, 8, 8, 8], [3, 3, 8, 8, 8, 8, 8, 8]]}, "diff": "cell(0,1) expected 0, got 8; cell(0,2) expected 3, got 8; cell(0,4) expected 8, got 3; cell(0,5) expected 0, got 3; cell(0,6) expected 3, got 8; ...32 cells differ in the overlapping region"}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=120893 err=None
- 2. compile_score: ready=False cost=None err=Graph must have exactly one Output node (found 0).
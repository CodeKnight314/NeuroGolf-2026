# Handoff — task304

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 7269, "points": 16.108625990515364, "params": 13, "memory": 7256, "arc_agi": {"right": 0, "wrong": 4}, "arc_gen": {"right": 0, "wrong": 262}, "error": null, "target_cost": 10279, "cheaper": true, "fail_example": {"input": [[1, 1, 7], [7, 4, 1], [5, 1, 7]], "expected": [[1, 1, 7, 1, 1, 7, 0, 0, 0], [7, 4, 1, 7, 4, 1, 0, 0, 0], [5, 1, 7, 5, 1, 7, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1, 1, 7], [0, 0, 0, 0, 0, 0, 7, 4, 1], [0, 0, 0, 0, 0, 0, 5, 1, 7], [0, 0, 0, 1, 1, 7, 0, 0, 0], [0, 0, 0, 7, 4, 1, 0, 0, 0], [0, 0, 0, 5, 1, 7, 0, 0, 0]], "predicted": [[1, 1, 10, 1, 1, 10, 1, 1], [10, 10, 1, 10, 10, 1, 10, 10, 1], [10, 1, 10, 10, 1, 10, 10, 1], [1, 1, 10, 1, 1, 10, 1, 1], [10, 10, 1, 10, 10, 1, 10, 10, 1], [10, 1, 10, 10, 1, 10, 10, 1], [1, 1, 10, 1, 1, 10, 1, 1], [10, 10, 1, 10, 10, 1, 10, 10, 1], [10, 1, 10, 10, 1, 10, 10, 1]]}, "diff": "size mismatch: expected 9x9, got 9x8; cell(0,2) expected 7, got 10 (no color: all channels <=0); cell(0,5) expected 7, got 10 (no color: all channels <=0); cell(0,6) expected 0, got 1; cell(0,7) expected 0, got 1; cell(1,0) expected 7, got 10 (no color: all channels <=0); ...57 cells differ in the overlapping region"}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=7269 err=None
- 3. compile_score: ready=False cost=7649 err=None
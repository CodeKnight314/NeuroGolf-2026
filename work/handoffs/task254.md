# Handoff — task254

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 5893, "points": 16.31847951516209, "params": 35, "memory": 5858, "arc_agi": {"right": 0, "wrong": 3}, "arc_gen": {"right": 0, "wrong": 262}, "error": null, "target_cost": 7956, "cheaper": true, "fail_example": {"input": [[0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 5, 0], [0, 0, 0, 5, 0, 0, 0, 5, 0], [0, 0, 0, 5, 0, 0, 0, 5, 0], [0, 0, 0, 5, 0, 5, 0, 5, 0], [0, 0, 0, 5, 0, 5, 0, 5, 0], [0, 0, 0, 5, 0, 5, 0, 5, 0], [0, 0, 0, 5, 0, 5, 0, 5, 0], [0, 5, 0, 5, 0, 5, 0, 5, 0]], "expected": [[0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0, 1, 0], [0, 2, 0, 0, 0, 0, 0, 1, 0]], "predicted": [[], [10, 10, 10, 10, 10, 10, 10, 1], [10, 10, 10, 10, 10, 10, 10, 1], [10, 10, 10, 10, 10, 10, 10, 1], [10, 10, 10, 10, 10, 10, 10, 1], [10, 10, 10, 10, 10, 10, 10, 1], [10, 10, 10, 10, 10, 10, 10, 1], [10, 10, 10, 10, 10, 10, 10, 1], [10, 2, 10, 10, 10, 10, 10, 1]]}, "diff": "predicted an empty grid; expected 9x9."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=5893 err=None
- 2. submit: ready=False cost=5893 err=None
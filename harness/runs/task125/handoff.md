# Handoff — task125

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 60325, "points": 13.992498109506768, "params": 925, "memory": 59400, "arc_agi": {"right": 3, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 13416, "cheaper": false, "note": "correct but NOT cheaper than the current 13416 (yours 60325). In optimize mode a solution is only accepted if cost < 13416. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node 'cumsum_row' uses unknown op 'CumSum'.
- 2. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 3. compile_score: ready=False cost=None err=Graph must have exactly one Output node (found 0).
- 4. compile_score: ready=True cost=60325 err=None
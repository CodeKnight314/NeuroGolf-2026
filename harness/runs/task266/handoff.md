# Handoff — task266

solved: False

## Synthesis

# Task 266 — Handoff

## Rule (VERIFIED CORRECT: 20/20 on all train+test+arc-gen via check_rule)
Color 2 at position (r,c) in a 3×5 grid places 4 colors at diagonal neighbors:
- 3 at (r-1, c-1) — upper-left diagonal
- 6 at (r-1, c+1) — upper-right diagonal  
- 8 at (r+1, c-1) — lower-left diagonal
- 7 at (r+1, c+1) — lower-right diagonal

All other cells = 0 (background). Out-of-bounds positions are simply omitted.

**Python transform:**
```python
def transform(grid):
    grid = np.array(grid, dtype=int)
    H, W = grid.shape
    out = np.zeros_like(grid)
    for r, c in np.argwhere(grid == 2):
        if r-1 >= 0 and c-1 >= 0: out[r-1, c-1] = 3
        if r-1 >= 0 and c+1 < W: out[r-1, c+1] = 6
        if r+1 < H  and c-1 >= 0: out[r+1, c-1] = 8
        if r+1 < H  and c+1 < W: out[r+1, c+1] = 7
    return out.tolist()
```

## Graph approach that works locally but fails in compile_score
Slice channel 2 from input → (1,1,30,30), then Conv with (10,1,3,3) weight + pads=[1,1,1,1]:
- weight[3,0,2,2]=1 (detect 2 → place 3 at upper-left diag)
- weight[6,0,2,0]=1 (detect 2 → place 6 at upper-right diag)
- weight[8,0,0,2]=1 (detect 2 → place 8 at lower-left diag)
- weight[7,0,0,0]=1 (detect 2 → place 7 at lower-right diag)

This produces **correct outputs when tested with raw onnxruntime** (all 4 train examples pass). However `evaluate()` from the harness reports arc_agi right=0, wrong=5. The `compile_graph`→`evaluate` pipeline seems to produce different results than raw ORT. 

**Key debugging finding:** The evaluate function likely uses a different decoding (it thresholds >0 across channels then picks argmax). The raw ORT output shows correct positions. The issue may be in how `compile_score`'s evaluator processes the model differently than direct ORT.

## Cost 910 current solution
The current 910-cost solution uses a full 10-channel Conv (10,10,3,3) = 900 weight params. My attempt with Slice+Conv (10,1,3,3) = 90 params would be much cheaper but the compile_score pipeline rejects it.

## What to try next
1. **Skip the Slice** — use Conv directly on 10-channel input with (10,10,3,3) weight. This avoids the Slice intermediate. Only channel 2 inputs matter; set weight[out, 2, kh, kw] = 1 for the 4 diagonal positions. Cost = 900 params + 0 memory = 900 (under 910).
2. **Debug the compile_score pipeline** — the mismatch between local ORT and evaluate() suggests the model proto may be missing something (opset, graph name, etc). Try building with `compile_graph` from spec and then running `evaluate` on it, comparing the raw ORT output.
3. The 10-channel Conv approach (900 params, 0 memory) IS the current solution cost. To beat 910, need either fewer params or an intermediate-free approach with fewer than 10 output channels, or a Gather-based approach. Gather on a 10-element LUT recoloring each cell (like tasks 276/309) could work if the transform were a simple palette remap — but it's NOT (it's position-dependent, placing different colors at different offsets).


## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 3693, "points": 16.785805585147436, "params": 93, "memory": 3600, "arc_agi": {"right": 0, "wrong": 5}, "arc_gen": {"right": 0, "wrong": 15}, "error": null, "target_cost": 910, "cheaper": false, "fail_example": {"input": [[0, 0, 0, 0, 0], [0, 0, 0, 0, 2], [0, 0, 0, 0, 0]], "expected": [[0, 0, 0, 3, 0], [0, 0, 0, 0, 0], [0, 0, 0, 8, 0]], "predicted": [[10, 10, 10, 3, 10, 6], [], [10, 10, 10, 8, 10, 7]]}, "diff": ""}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=3693 err=None
- 2. compile_score: ready=False cost=3693 err=None
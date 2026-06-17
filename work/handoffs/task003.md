# Handoff — task003

solved: False

## Synthesis
## Task 003 - Rule & Status

### Verified Rule (265/265 all_match via check_rule)
The transform is: find the smallest period P of the input rows (P is the smallest value such that row[i] == row[i+P] for all valid i). Then tile the first P rows cyclically to fill H + H//2 rows total, and recolor all non-zero cells from color 1 to color 2.

```python
def transform(grid):
    g = np.array(grid)
    H, W = g.shape
    P = H
    for p in range(1, H):
        ok = True
        for i in range(H - p):
            if not np.array_equal(g[i], g[i + p]):
                ok = False
                break
        if ok:
            P = p
            break
    tile = g[:P]
    out_H = H + H // 2
    out = np.zeros((out_H, W), dtype=int)
    for i in range(out_H):
        out[i] = tile[i % P]
    out = np.where(out == 1, 2, 0)
    return out.tolist()
```

### What was built (spec.json in working dir)
A graph with: input → Slice grid(1,10,6,3) → hash via weighted ReduceSum → period detection via pairwise hash comparison (P=2,3,4,5) → Less validity checks → Where cascade → Concat base[0..5] + extra[3] → Gather rows on ch1 → Pad(1,1,9,3)→(1,1,30,30) → Conv(10,1,1,1) recolor → output.

### Problem encountered
The spec compiles successfully (model.onnx exists) and **passes all 4 train+test examples when run manually via onnxruntime** (verified: argmax decoding produces exact expected grids). However, **compile_score reports ready:false with all examples wrong**, showing predicted values like "10" (not a valid 0-9 color). The discrepancy between manual ORT evaluation and compile_score's grader was never resolved. Possible causes:
1. compile_graph transforms the graph in ways that change semantics (e.g., optimizing constant branches of Where)
2. The grader uses a different evaluation pipeline than raw ORT
3. The Slice/Pad/Conv interaction behaves differently in the compiled model vs the spec

### All examples are 6x3 → 9x3
Verified: all 4 train+test AND all 261 arc-gen examples are exactly 6×3 input → 9×3 output.

### Key simplification possible
Since all inputs are 6×3, the extra rows are always the first 3 rows of the input (H//2=3). The period detection selects which of the first P rows to repeat, but the output is always 6 input rows + 3 more rows. The specific gather indices for the extra 3 rows depend on P:
- P=2: [0,1,0], P=3: [0,1,2], P=4: [2,3,0], P=5: [1,2,3], P=6(default): [0,1,2]

### Alternative simpler approach to try
Since all examples are 6×3→9×3, consider: just hardcode a single 9-element Gather index that works for the MOST COMMON period, and use the period detection only to adjust the last 3 indices. Or even simpler: since the output is always "input rows repeated once (with period) + first half repeated", a Gather with 9 indices from a Where cascade should work.

### Next steps for another model
1. Debug WHY compile_score disagrees with manual ORT evaluation - check if compile_graph's CSE/constant-folding breaks the Where cascade
2. Try building the model directly with onnx.helper (bypass spec compiler) and use evaluate() to test
3. If the Where cascade is the issue, try alternative period detection (e.g., compute diff tensors directly and use ReduceSum+Greater instead of hash comparison)
4. Consider a completely different graph: since all examples are 6×3, maybe use a single Conv with a carefully constructed kernel that does the tiling+recolor in one step

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 5685, "points": 16.354413593815366, "params": 93, "memory": 5592, "arc_agi": {"right": 0, "wrong": 4}, "arc_gen": {"right": 0, "wrong": 261}, "error": null, "target_cost": 1190, "cheaper": false, "fail_example": {"input": [[1, 1, 1], [0, 1, 0], [0, 1, 0], [1, 1, 1], [0, 1, 0], [0, 1, 0]], "expected": [[2, 2, 2], [0, 2, 0], [0, 2, 0], [2, 2, 2], [0, 2, 0], [0, 2, 0], [2, 2, 2], [0, 2, 0], [0, 2, 0]], "predicted": [[2, 2, 2], [10, 2], [10, 2], [2, 2, 2], [10, 2], [10, 2], [2, 2, 2], [10, 2], [10, 2]]}, "diff": ""}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=5685 err=None
- 2. compile_score: ready=False cost=5685 err=None
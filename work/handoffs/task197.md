# Handoff — task197

solved: False

## Synthesis
## Task 197 - SYNTHESIS

### Rule (VERIFIED 267/267 via check_rule)
For each non-empty row below the first non-empty "template" row:
1. Build a color mapping: for each column j in the partial row that has a value, map template_color[j] → partial_value[j]
2. Apply mapping across full width: for each column c, output[r,c] = mapping[template_color[c]]

### Key Insight for Efficient ONNX
The mapping can be expressed as a **column remap**: for each output column c, read from input column `first_pos[template_color[c]]`, where `first_pos[ch]` = first column where template has color ch. Then: `output[r,c] = input[r, remap[c]]`. This is a single `Gather(input, remap, axis=3)` on the full grid. Empty rows stay zero (all inputs zero → output zero). Template row is preserved (remap maps each column to a same-color column with same value).

### What I Built & Where It Broke
ONNX model with 18 nodes: Slice(channels 1-9) → ReduceMax → ArgMax to find template row → Gather template row → ArgMax for first_pos per channel + tmpl_colors per column → MatMul(tmpl_T, first_pos) to compute remap → Gather(input, remap, axis=3) → Mul(col_occ mask).

**Bug 1 (FIXED in 2nd attempt):** Used ReduceMax over ALL 10 channels to find template row. Row 0 has background (channel 0 = 1 in grid area), so ArgMax returned row 0 instead of the actual template row. **Fix:** Slice channels 1-9 first, then ReduceMax+ArgMax.

**Bug 2 (need to verify):** The 2nd attempt model was built correctly but I hit a missing import error (`ort` not defined before session creation). The model was saved to `model.onnx` but not tested.

### Concrete Next Steps
1. Rebuild the exact same model (2nd attempt code is correct), fix the import order (add `import onnxruntime as ort` before session creation), and test on train+test examples.
2. If it passes, create the spec JSON and run `compile_score`.
3. The spec should have ~18 nodes: Slice, ReduceMax(x2), ArgMax(x4), Squeeze(x5), Gather(x2), Reshape(x3), Transpose, Cast(x2), MatMul, Mul — very low cost (~few KB intermediates, minimal params for reshape constants).

### The working numpy transform (for verification)
```python
def transform(grid):
    grid = np.array(grid)
    H, W = grid.shape
    template_row = template_r = None
    for r in range(H):
        if np.any(grid[r] > 0):
            template_row = grid[r]; template_r = r; break
    if template_row is None: return grid.tolist()
    out = grid.copy()
    for r in range(H):
        if r == template_r or not np.any(grid[r] > 0): continue
        mapping = {}
        for j in range(W):
            if grid[r,j] > 0: mapping[template_row[j]] = grid[r,j]
        for j in range(W):
            if template_row[j] in mapping: out[r,j] = mapping[template_row[j]]
    return out.tolist()
```

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 2757, "points": 17.078101588976203, "params": 31, "memory": 2726, "arc_agi": {"right": 0, "wrong": 5}, "arc_gen": {"right": 0, "wrong": 262}, "error": null, "target_cost": 19661, "cheaper": true, "fail_example": {"input": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [2, 2, 1, 2, 1, 2, 1, 1, 2, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [8, 8, 3, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 4, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [6, 6, 8, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 6, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], "expected": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [2, 2, 1, 2, 1, 2, 1, 1, 2, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [8, 8, 3, 8, 3, 8, 3, 3, 8, 3], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 4, 1, 4, 1, 4, 4, 1, 4], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [6, 6, 8, 6, 8, 6, 8, 8, 6, 8], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 6, 1, 6, 1, 6, 6, 1, 6], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], "predicted": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [2, 2, 2, 2, 2, 2, 2, 2, 2, 2], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [8, 8, 8, 8, 8, 8, 8, 8, 8, 8], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [6, 6, 6, 6, 6, 6, 6, 6, 6, 6], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]}, "diff": "cell(1,2) expected 1, got 2; cell(1,4) expected 1, got 2; cell(1,6) expected 1, got 2; cell(1,7) expected 1, got 2; cell(1,9) expected 1, got 2; ...25 cells differ in the overlapping region"}

## Attempt trail (verifier results)
- 1. compile_score: ready=None cost=None err=tool compile_score raised: [Errno 2] No such file or directory: '/root/run_python/spec.json'
- 2. compile_score: ready=False cost=2757 err=None
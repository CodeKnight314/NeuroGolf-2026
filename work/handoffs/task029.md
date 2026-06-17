# Handoff — task029

solved: False

## Synthesis
## Task 029: Crop interior of separator-color rectangle

### Verified Rule (check_rule: 266/266 all_match)
The input grid contains colored frames (rectangles). The output is the interior of the largest separator-color rectangle.

```python
def transform(grid):
    inp = np.array(grid)
    h, w = inp.shape
    best_score = -1
    best = None
    for sep_color in range(1, 10):
        mask = (inp == sep_color).astype(int)
        rows_with = np.where(mask.any(axis=1))[0]
        cols_with = np.where(mask.any(axis=0))[0]
        if len(rows_with) < 2 or len(cols_with) < 2:
            continue
        r1, r2 = rows_with[0], rows_with[-1]
        c1, c2 = cols_with[0], cols_with[-1]
        if r2 <= r1 or c2 <= c1:
            continue
        row_counts = mask.sum(axis=1)
        col_counts = mask.sum(axis=0)
        max_row = int(row_counts.max())
        width = c2 - c1 + 1
        height = r2 - r1 + 1
        # Border check: top/bottom rows and left/right cols must be substantially filled
        rc1 = int(row_counts[r1])
        rc2v = int(row_counts[r2])
        cc1 = int(col_counts[c1])
        cc2v = int(col_counts[c2])
        border_ok = (rc1 >= width//2 and rc2v >= width//2 and 
                    cc1 >= height//2 and cc2v >= height//2)
        interior = inp[r1+1:r2, c1+1:c2]
        if not border_ok or interior.size == 0:
            continue
        if max_row > best_score:
            best_score = max_row
            best = interior
    return best.tolist() if best is not None else grid
```

### Scoring logic (key discrimination)
1. For each color 1-9, find bbox (first/last row/col with that color)
2. **Border check**: count of color in each border row must be ≥ half the frame width (prevents false positives where total==perimeter by coincidence, e.g., color 5 in arc-gen example)
3. **Score = max_row_count** (the maximum count of that color in any single row)
4. Select the color with the highest score; crop interior = inp[r1+1:r2, c1+1:c2]

### Approaches tried
1. **Perimeter check (|total - perimeter| < 0.5)**: Failed on arc-gen — false positive when non-separator color coincidentally has total=perimeter. Got 250/266.
2. **max_row * max_col score**: Ties on 34 examples — not unique discriminator alone.
3. **Border-row/col count verification + max_row score**: 266/266 ✓

### Graph status
- **Working spec at spec.json has 118 nodes but has a duplicate node error** (`src_r_30` defined twice). Quick fix: rename one of the duplicate `src_r_30` nodes. The spec was never successfully compiled.
- The graph works in (1,10,30) and (1,10) shapes for per-channel stats, only using (1,10,30,30) for the final Gather crop + output.
- Cost estimate: ~36KB (one Gather intermediate) + small tensors ≈ 38K, well under 61542 target.

### Concrete next steps
1. Fix the duplicate `src_r_30` node ID in spec.json (rename the first one to e.g. `src_r_times30`)
2. compile_score → should go ready:true since the rule is verified
3. If shape errors occur, the key dimensions are: arange as (1,1,30,1)/(1,1,1,30) for 4D broadcast, (1,10) for per-channel, Gather on (1,10,900) with (900,) indices
4. If the spec-JSON path is too bloated, build the ModelProto directly with onnx.helper in run_python for better control

## Best partial seen
- arc-gen/agi pass fraction: 0.9549
- best score: {"ready": false, "cost": 140506, "points": 13.146994528529545, "params": 88, "memory": 140418, "arc_agi": {"right": 4, "wrong": 0}, "arc_gen": {"right": 250, "wrong": 12}, "error": null, "target_cost": 61542, "cheaper": false, "fail_example": {"input": [[5, 0, 4, 4, 0, 6, 0, 0, 0, 0, 5, 4, 6, 6, 5], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 6, 6], [1, 0, 4, 0, 6, 6, 0, 5, 6, 0, 6, 4, 1, 6, 0], [1, 0, 6, 6, 5, 0, 4, 4, 5, 0, 0, 6, 1, 0, 0], [1, 4, 5, 6, 4, 0, 6, 6, 5, 5, 6, 5, 1, 5, 4], [1, 0, 5, 6, 0, 0, 5, 6, 5, 4, 6, 4, 1, 6, 5], [1, 6, 5, 0, 5, 4, 0, 4, 4, 5, 4, 5, 1, 0, 5], [1, 6, 6, 5, 5, 0, 6, 6, 6, 0, 0, 4, 1, 4, 4], [1, 5, 6, 4, 6, 6, 4, 0, 6, 0, 6, 4, 1, 6, 0], [1, 0, 5, 6, 4, 4, 4, 6, 5, 5, 5, 6, 1, 4, 5], [1, 0, 5, 5, 4, 6, 5, 0, 4, 5, 5, 4, 1, 0, 0], [1, 4, 6, 6, 6, 5, 0, 5, 0, 4, 4, 6, 1, 4, 0], [1, 6, 5, 5, 5, 0, 6, 6, 0, 4, 5, 4, 1, 4, 5], [1, 5, 5, 6, 0, 4, 5, 6, 6, 5, 5, 6, 1, 0, 0], [1, 6, 0, 0, 4, 6, 4, 6, 4, 0, 5, 4, 1, 5, 5], [1, 0, 6, 4, 4, 6, 5, 6, 4, 4, 5, 0, 1, 4, 5], [1, 5, 4, 6, 5, 4, 4, 5, 0, 0, 0, 0, 1, 6, 4], [1, 6, 5, 5, 4, 4, 4, 4, 4, 6, 6, 5, 1, 4, 6], [1, 4, 6, 0, 4, 0, 6, 4, 4, 0, 0, 6, 1, 4, 0], [1, 6, 6, 6, 0, 0, 5, 5, 0, 4, 0, 0, 1, 5, 0], [1, 5, 0, 4, 5, 5, 5, 4, 6, 4, 0, 5, 1, 6, 5], [1, 4, 5, 4, 6, 4, 5, 0, 5, 6, 4, 6, 1, 4, 5], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 6]], "expected": [[0, 4, 0, 6, 6, 0, 5, 6, 0, 6, 4], [0, 6, 6, 5, 0, 4, 4, 5, 0, 0, 6], [4, 5, 6, 4, 0, 6, 6, 5, 5, 6, 5], [0, 5, 6, 0, 0, 5, 6, 5, 4, 6, 4], [6, 5, 0, 5, 4, 0, 4, 4, 5, 4, 5], [6, 6, 5, 5, 0, 6, 6, 6, 0, 0, 4], [5, 6, 4, 6, 6, 4, 0, 6, 0, 6, 4], [0, 5, 6, 4, 4, 4, 6, 5, 5, 5, 6], [0, 5, 5, 4, 6, 5, 0, 4, 5, 5, 4], [4, 6, 6, 6, 5, 0, 5, 0, 4, 4, 6], [6, 5, 5, 5, 0, 6, 6, 0, 4, 5, 4], [5, 5, 6, 0, 4, 5, 6, 6, 5, 5, 6], [6, 0, 0, 4, 6, 4, 6, 4, 0, 5, 4], [0, 6, 4, 4, 6, 5, 6, 4, 4, 5, 0], [5, 4, 6, 5, 4, 4, 5, 0, 0, 0, 0], [6, 5, 5, 4, 4, 4, 4, 4, 6, 6, 5], [4, 6, 0, 4, 0, 6, 4, 4, 0, 0, 6], [6, 6, 6, 0, 0, 5, 5, 0, 4, 0, 0], [5, 0, 4, 5, 5, 5, 4, 6, 4, 0, 5], [4, 5, 4, 6, 4, 5, 0, 5, 6, 4, 6]], "predicted": [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 6], [0, 4, 0, 6, 6, 0, 5, 6, 0, 6, 4, 1, 6], [0, 6, 6, 5, 0, 4, 4, 5, 0, 0, 6, 1, 0], [4, 5, 6, 4, 0, 6, 6, 5, 5, 6, 5, 1, 5], [0, 5, 6, 0, 0, 5, 6, 5, 4, 6, 4, 1, 6], [6, 5, 0, 5, 4, 0, 4, 4, 5, 4, 5, 1, 0], [6, 6, 5, 5, 0, 6, 6, 6, 0, 0, 4, 1, 4], [5, 6, 4, 6, 6, 4, 0, 6, 0, 6, 4, 1, 6], [0, 5, 6, 4, 4, 4, 6, 5, 5, 5, 6, 1, 4], [0, 5, 5, 4, 6, 5, 0, 4, 5, 5, 4, 1, 0], [4, 6, 6, 6, 5, 0, 5, 0, 4, 4, 6, 1, 4], [6, 5, 5, 5, 0, 6, 6, 0, 4, 5, 4, 1, 4], [5, 5, 6, 0, 4, 5, 6, 6, 5, 5, 6, 1, 0], [6, 0, 0, 4, 6, 4, 6, 4, 0, 5, 4, 1, 5], [0, 6, 4, 4, 6, 5, 6, 4, 4, 5, 0, 1, 4], [5, 4, 6, 5, 4, 4, 5, 0, 0, 0, 0, 1, 6], [6, 5, 5, 4, 4, 4, 4, 4, 6, 6, 5, 1, 4], [4, 6, 0, 4, 0, 6, 4, 4, 0, 0, 6, 1, 4], [6, 6, 6, 0, 0, 5, 5, 0, 4, 0, 0, 1, 5], [5, 0, 4, 5, 5, 5, 4, 6, 4, 0, 5, 1, 6]]}, "diff": "size mismatch: expected 20x11, got 20x13; cell(0,0) expected 0, got 1; cell(0,1) expected 4, got 1; cell(0,2) expected 0, got 1; cell(0,3) expected 6, got 1; cell(0,4) expected 6, got 1; ...170 cells differ in the overlapping region"}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=None err=Node 'r1_sel_reshape' references unknown node 'shape_scalar'.
- 3. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Mul, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in rank: (7) vs (4)

- 4. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Mul, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in rank: (7) vs (4)

- 5. compile_score: ready=False cost=140506 err=None
- 6. compile_score: ready=False cost=None err=Duplicate node id 'src_r_30'.
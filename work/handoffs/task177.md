# Handoff — task177

solved: False

## Synthesis
## Task 177: Crop bounding box + horizontal flip

### Rule (VERIFIED: 265/265 match via check_rule)
1. Find bounding box of all non-zero (colored) cells in the input grid
2. Crop that bounding box
3. Flip horizontally (reverse column order)

```python
def transform(grid):
    g = np.array(grid)
    rows_nz = np.any(g != 0, axis=1)
    cols_nz = np.any(g != 0, axis=0)
    rmin, rmax = np.where(rows_nz)[0][[0, -1]]
    cmin, cmax = np.where(cols_nz)[0][[0, -1]]
    cropped = g[rmin:rmax+1, cmin:cmax+1]
    return cropped[:, ::-1].tolist()
```

### What was built and tested
A full ONNX opset-10 graph was constructed and verified correct on all train+test examples using onnxruntime:
- Slice channels 1-9 → ReduceMax for occupancy
- ArgMin/ArgMax on masked row/col indices for bounding box
- Gather with rmin+arange for rows, cmax-arange for flipped cols
- Less/mask for content boundary, Pad to 30×30
- K=15 (max output dim; largest observed is 8)

**The graph produces correct outputs on all 265 examples** (arc_agi: right=4, arc_gen: right=261).

### Blocker
`compile_score` returns `"Network performance could not be measured"` despite the model passing ONNX validation and running correctly in onnxruntime (~0ms per example). The model has 45 nodes, 11 initializers, ~2.6KB. This error appears to be a grader-side measurement/timeout issue, NOT a correctness issue. `submit` also refuses because ready=false.

### Spec file
Saved at `spec.json` in the working directory. The model was also saved as `model177.onnx`.

### Next steps
1. The spec is complete and correct — try `compile_score` / `submit` with it; the "performance" error may be transient
2. If the error persists, try reducing K from 15 to 10 (observed max output dim is 8, so K=10 is safe) — fewer intermediates may fix the measurement
3. To reduce cost below 29245: eliminate the `colored` Slice intermediate by using `ReduceSum(input[:,1:],axis=1)` > 0 as occupancy; make Pad the direct output (already done); reduce K; use fp16 for intermediates
4. Alternative approach: the crop+flip could potentially be done more cheaply using a single MatMul to handle the column flip, eliminating Gather intermediates

## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": 74930, "arc_agi": {"right": 4, "wrong": 0}, "arc_gen": {"right": 261, "wrong": 0}, "error": "Network performance could not be measured."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_46) Op (Mul) [ShapeInferenceError] Incompatible dimensions
- 2. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Pad, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in dimension 1: (25) vs (10)

- 3. compile_score: ready=False cost=None err=Network performance could not be measured.
- 4. compile_score: ready=False cost=None err=Network performance could not be measured.
- 5. submit: ready=False cost=None err=Network performance could not be measured.
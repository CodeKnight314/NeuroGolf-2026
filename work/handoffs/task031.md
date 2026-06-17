# Handoff — task031

solved: False

## Synthesis
## Task 031 Handoff

### Rule (VERIFIED: check_rule 266/266 all_match)
Crop the bounding box of non-zero cells and shift the crop to the top-left corner. Pure bbox-crop operation.

```python
def transform(grid):
    g = np.array(grid)
    rows = np.any(g != 0, axis=1)
    cols = np.any(g != 0, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return g[rmin:rmax+1, cmin:cmax+1].tolist()
```

### Approaches tried
1. **Mask-only (no Gather)**: row_mask × col_mask × input. Zeros out-of-bbox cells but doesn't shift content. Fails: output is same size as input.
2. **Gather + Mask (spec.json, 48 nodes, cost 81322)**: 
   - `ReduceMax(in, axis=1)` → occupancy (1,30,30)
   - `ReduceSum` → row_sum (1,30), col_sum (1,30)
   - `Greater(row_sum, 0)` → `Cast(to=1)` → `ArgMax` → r_min (first nonzero row)
   - `Gather(row_gt_f, rev_idx, axis=1)` → reversed, `ArgMax` → last nonzero from end → r_max = 29 - that
   - Same for c_min, c_max
   - `oh1 = r_max - r_min + 1`, `ow1 = c_max - c_min + 1`
   - `Less(arange, oh1)` → row_mask, `Less(arange, ow1)` → col_mask → broadcast to (1,1,30,30)
   - `Clip(r_min + arange, 0, 29)` → Cast INT64 → `Gather(input, r_idx, axis=2)`
   - Same for c_idx → `Gather(..., c_idx, axis=3)` 
   - `Mul(gathered, mask)` → output
   
   **Bug**: compile_score returns predicted=output identical to input (no crop applied). Manual numpy trace shows the logic is correct. Likely an ONNX graph construction issue (node ordering, type mismatch between bool/float intermediates, or the debug extra-output addition that corrupted the model proto). The rule is correct but the graph has a construction bug I couldn't resolve.

### Cost analysis
- Target cost: 18616. Current broken graph cost: 81322 (48 nodes).
- The Gather+Mask approach is inherently expensive due to many (1,*,30,30) intermediates.
- A cheaper approach: two `Conv(input, ones(1×10,k,k))` with `ArgMax` to find bbox corners, then Gather crop. Or use the `Gather-to-small-K` pattern from the playbook to crop directly.

### Concrete next steps
1. Fix the Gather+Mask spec: debug by adding intermediate model outputs one at a time via `onnx.helper` and running `ort.InferenceSession` to find where the computation diverges from numpy. The issue is likely a type mismatch (Greater returns bool, ArgMax needs float) or the output node picking up the wrong tensor.
2. Consider a simpler 2-Conv approach: `Conv(occ, ones)` with ArgMax on the result to find bbox bounds, then 2 Gather ops to crop rows and cols.
3. The key insight: Gather with `r_idx = Clip(r_min + arange, 0, 29)` + a (1,1,oh,ow) mask should work if the graph is constructed correctly. The logic is sound; only the ONNX wiring needs fixing.

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 7989, "points": 16.014179125517956, "params": 9, "memory": 7980, "arc_agi": {"right": 0, "wrong": 4}, "arc_gen": {"right": 0, "wrong": 262}, "error": null, "target_cost": 18616, "cheaper": true, "fail_example": {"input": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 6, 6, 6, 6, 0, 0, 0, 0], [0, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0], [0, 0, 6, 0, 6, 0, 0, 0, 0, 0, 0, 0], [0, 0, 6, 6, 6, 6, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], "expected": [[0, 0, 6, 6, 6, 6], [0, 0, 6, 0, 0, 0], [6, 0, 6, 0, 0, 0], [6, 6, 6, 6, 0, 0]], "predicted": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 6, 6, 6, 6, 0, 0, 0, 0], [0, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0], [0, 0, 6, 0, 6, 0, 0, 0, 0, 0, 0, 0], [0, 0, 6, 6, 6, 6, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]}, "diff": "size mismatch: expected 4x6, got 12x12; cell(0,2) expected 6, got 0; cell(0,3) expected 6, got 0; cell(0,4) expected 6, got 0; cell(0,5) expected 6, got 0; cell(1,2) expected 6, got 0; ...11 cells differ in the overlapping region"}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=7989 err=None
- 2. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(int64) and tensor(float) in node (safe_name_21).
- 3. compile_score: ready=False cost=None err=onnxruntime.capi.onnxruntime_pybind11_state.RuntimeException: [ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : Non-zero status code returned while running ArgMax node. Name:'safe_name_18' Status Message:
- 4. compile_score: ready=False cost=None err=Duplicate node id 'oh'.
- 5. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Mul, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in rank: (6) vs (4)

- 6. compile_score: ready=False cost=81322 err=None
# Handoff — task177

solved: False

## Synthesis
## Task 177: Crop bounding box + horizontal flip

### Rule (VERIFIED: 265/265 via check_rule)
1. Find bounding box of all non-zero cells in input grid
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

### What was built and failed
Two ONNX specs were built in spec format (66 nodes, K=10):
- **spec_v5.json**: Correct logic but `Compile score` error: `Mul` gets mixed int64/float inputs at node safe_name_33 — likely the `rmK_4d` (bool Cast to float) multiplied with `cmK_4d` (bool Cast to float), but one path ended up int64.
- **Previous attempt (spec.json)**: 58 nodes, K=15, passed onnxruntime locally but `compile_score` returned "Network performance could not be measured" (5 attempts).

### Architecture
1. Slice channels 1-9 → ReduceMax → occupancy mask
2. ReduceMax rows/cols → row_occ/col_occ projections
3. Masked ArgMin/ArgMax → rmin,rmax,cmin,cmax (bbox coords)
4. Clip(rmin+arange(K), 0, 29) → row gather indices; Clip(cmax-arange(K), 0, 29) → col gather indices (flip)
5. Gather on in → g_full (1,10,K,K)
6. Content mask: (arange(K)<h) * (arange(K)<w) → mask
7. g_full * mask → Pad to 30x30 → output

### Concrete next steps
1. Fix the type error: ensure ALL Mul/Add/Sub inputs are float. The issue is likely `rmK_4d` or `cmK_4d` — verify Cast "to" attribute is 1 (FLOAT not INT64). Check `safe_name_33` corresponds to which Mul node. In Cast node attrs, `"to": 1` = FLOAT, `"to": 7` = INT64.
2. Alternatively, build the ONNX model directly via `onnx.helper` (as done previously — that model validated OK and ran correctly) and find out why `compile_score` reports "performance could not be measured" — possibly reduce K to 10 (was 15), reduce node count, or use opset 14.
3. The K=10 version with onnx.helper could be tried — observed max output is 7x8.
4. The "Network performance could not be measured" error might be a grader timeout issue with complex graphs. Try minimizing intermediate tensors.

## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": 74930, "arc_agi": {"right": 4, "wrong": 0}, "arc_gen": {"right": 261, "wrong": 0}, "error": "Network performance could not be measured."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Network performance could not be measured.
- 2. compile_score: ready=False cost=None err=Node 'rmax_occ' references unknown node 'colored'.
- 3. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 4. compile_score: ready=False cost=None err=Constant '_empty' expects 1 value(s) for dims [], got 0.
- 5. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type parameter (T) of Optype (Mul) bound to different types (tensor(int64) and tensor(float) in node (safe_name_33).
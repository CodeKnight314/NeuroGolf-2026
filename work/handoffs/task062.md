# Handoff — task062

solved: False

## Synthesis
## Task 062 - Recolor by reflection

### Rule (VERIFIED 267/267 via check_rule):
1. Find the **dominant color** (most frequent non-zero cell)
2. Find the **bounding box** of dominant cells
3. Count **non-dominant cells outside each edge** of the bbox (above/below/left/right)
4. The edge direction with the **most** non-dominant cells defines the **reflection axis** (e.g., if most non-dominant cells are above the bbox, reflect about top edge at rmin-0.5)
5. **Reflect** all dominant cells about that axis (new_pos = 2*edge - old_pos, clipped to [0,29])
6. **Output**: hull of original + reflected dominant cells → dominant color, everything else → color 3 (green background)

### Verified Python transform:
```python
def transform(grid):
    inp = np.array(grid)
    H, W = inp.shape
    nz = inp[inp > 0]
    if len(nz) == 0: return grid
    colors, counts = np.unique(nz, return_counts=True)
    dom_color = int(colors[np.argmax(counts)])
    dom_mask = (inp == dom_color)
    nondom_mask = (inp > 0) & (inp != dom_color)
    dom_rows, dom_cols = np.where(dom_mask)
    rmin, rmax = int(dom_rows.min()), int(dom_rows.max())
    cmin, cmax = int(dom_cols.min()), int(dom_cols.max())
    nd_rows, nd_cols = np.where(nondom_mask)
    if len(nd_rows) == 0:
        out = np.full((H,W), 3, dtype=int); out[dom_mask] = dom_color; return out.tolist()
    dists = [np.sum(nd_rows < rmin), np.sum(nd_rows > rmax), np.sum(nd_cols < cmin), np.sum(nd_cols > cmax)]
    best = np.argmax(dists)
    if best == 0: axis_row, axis_col = rmin - 0.5, None
    elif best == 1: axis_row, axis_col = rmax + 0.5, None
    elif best == 2: axis_row, axis_col = None, cmin - 0.5
    else: axis_row, axis_col = None, cmax + 0.5
    out = np.full((H,W), 3, dtype=int)
    out[dom_mask] = dom_color
    for r, c in zip(dom_rows, dom_cols):
        if axis_row is not None:
            nr = int(2*axis_row - r)
            if 0 <= nr < H: out[nr, c] = dom_color
        else:
            nc = int(2*axis_col - c)
            if 0 <= nc < W: out[r, nc] = dom_color
    return out.tolist()
```

### What was tried:
- Built a 77-node opset-11 ONNX graph in Python using onnx.helper. Hit multiple formatting issues (reserved "output" name, wrong Cast type codes for FLOAT/BOOL, Clip attribute vs input format, topological sort order with string refs vs variable refs).
- The spec JSON was written to spec.json but never successfully compile_score'd.
- The onnx model was saved to task062.onnx but never validated end-to-end.

### Current cost to beat: 26096
### My approach would likely cost: ~76 ops + 16 initializers. The many full-grid intermediates (dom_mask, ndom, rm, hm, vm, hull = 6 × 36KB = 216KB) suggest cost >> 26096. The current solution's Conv+MatMul approach is likely more efficient.

### Concrete next steps:
1. **Convert the verified numpy rule to spec.json correctly** - fix: Cast to=1 for FLOAT, to=9 for BOOL, to=7 for INT64; Clip takes 3 inputs not attributes; output node references last op's ID; no node named "output"
2. **Or golf the existing 26096 solution** - run golf_search on the current spec; use cost_breakdown to find heaviest nodes; try fp16 intermediates; collapse the hull-computation into fewer intermediates by working in projections where possible
3. **Key insight for cheaper build**: The hull mask can potentially be computed more cheaply by: (a) computing dom_mask once, (b) using a single Gather for the reflected version with precomputed indices, (c) the final Where with bool condition. Main cost driver is 6 full-grid (1,1,30,30) intermediates.

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(float)' of input parameter (safe_name_68) of operator (Where) in node (safe_name_91) is invalid.", "hint": "The graph failed ONNX validation. Check each op's exact opset-10 input/attribute layout with op_help('<Op>') \u2014 a common cause is passing as an attribute something opset-10 wants as an input."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=None err=Graph must have exactly one Output node (found 0).
- 3. compile_score: ready=False cost=None err=Node 'out' references unknown node 'out_final'.
- 4. compile_score: ready=False cost=None err=Attribute 'axes' has an invalid value 3: 'int' object is not iterable
- 5. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(float)' of input parameter (safe_name_68) of operator (Where) in node (safe_name_91) is invalid.
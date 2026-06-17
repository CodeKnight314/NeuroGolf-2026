# Handoff — task379

solved: False

## Synthesis
# Task 379 Handoff

## Rule (VERIFIED CORRECT on all 266 examples via check_rule)

Grid has full rows OR full columns of color 8, plus scattered color-2 dots.

**Rule:** Each color-2 dot extends a line perpendicular to the 8-lines toward the nearest full row/column. At each intersection (where the line meets the 8-line), a 3×3 halo appears (center=2, 8 neighbors=8). Lines are drawn between dot and its nearest full-line(s) in each direction.

## Verified Python transform
```python
def transform(grid):
    grid = np.array(grid); h, w = grid.shape; out = grid.copy()
    ch8 = (grid == 8); ch2 = (grid == 2)
    full_rows = np.where(ch8.all(axis=1))[0]
    full_cols = np.where(ch8.all(axis=0))[0]
    dots = list(zip(np.where(ch2)[0], np.where(ch2)[1]))
    if len(full_rows) > 0 and len(full_cols) == 0:
        for dr, dc in dots:
            above = full_rows[full_rows < dr]
            if len(above) > 0:
                fr = above.max()
                out[min(dr,fr):max(dr,fr)+1, dc] = 2
                for rr in range(max(0,fr-1), min(h,fr+2)):
                    for cc in range(max(0,dc-1), min(w,dc+2)):
                        out[rr,cc] = 2 if (rr==fr and cc==dc) else 8
            below = full_rows[full_rows > dr]
            if len(below) > 0:
                fr = below.min()
                out[min(dr,fr):max(dr,fr)+1, dc] = 2
                for rr in range(max(0,fr-1), min(h,fr+2)):
                    for cc in range(max(0,dc-1), min(w,dc+2)):
                        out[rr,cc] = 2 if (rr==fr and cc==dc) else 8
    elif len(full_cols) > 0 and len(full_rows) == 0:
        for dr, dc in dots:
            left = full_cols[full_cols < dc]
            if len(left) > 0:
                fc = left.max()
                out[dr, min(dc,fc):max(dc,fc)+1] = 2
                for rr in range(max(0,dr-1), min(h,dr+2)):
                    for cc in range(max(0,fc-1), min(w,fc+2)):
                        out[rr,cc] = 2 if (rr==dr and cc==fc) else 8
            right = full_cols[full_cols > dc]
            if len(right) > 0:
                fc = right.min()
                out[dr, min(dc,fc):max(dc,fc)+1] = 2
                for rr in range(max(0,dr-1), min(h,dr+2)):
                    for cc in range(max(0,fc-1), min(w,fc+2)):
                        out[rr,cc] = 2 if (rr==dr and cc==fc) else 8
    return out.tolist()
```

## ONNX Construction Approach (built, partially working)
- Extract ch8, ch2 from input via Slice
- Detect full rows/cols via ReduceMax + Sub + Mul
- Propagate dots using iterated Pad+Slice shift with MaxPool barriers (doubling strategy 1,2,4,8,16)
- Boundary correction: ArgMax→Cast→Sub→Greater for min/max dot position
- Cummax of full_row/full_col for "any full above/below/left/right"
- Halos: 3x3 MaxPool on intersection mask
- Output: Where(line_mask, ch2, Where(halo, ch8, input))

## Bug Found (needs fixing)
The last ONNX model failed with: `Type 'tensor(bool)' of input parameter of operator (Max)`. The issue is that `Greater` returns BOOL and I was using `Max([bool_tensor, float_tensor])`. **Fix:** Cast all `Greater` outputs to FLOAT (Cast to=1) before using in Max operations. There were 4 such locations (above_ok, below_ok, left_ok, right_ok boundary corrections).

## What to do next
1. Take the working ONNX model at `/tmp/t379.onnx` (278 nodes, validated by onnx.checker)
2. Add `Cast(to=1)` after each of the 4 `Greater` nodes used in `Max` operations in the boundary correction section
3. Convert to spec JSON and compile_score
4. If working, try golf_search to reduce cost below 71699
5. If too expensive, consider simplifying: the propagation uses 10 Pad+Slice+MaxPool+Mul+Max ops per direction (5 scales × 2 directions), which is ~100 ops just for propagation. A simpler approach might compute the answer directly per cell.

## Alternative cheaper approach
Instead of propagation, compute the output per cell directly:
- For each cell (r,c) in the full-rows case: it becomes color 2 if there exists a dot at (r_dot, c) such that c==c and r is between r_dot and the nearest full row. This is: `line[r,c] = OR over dots at (rd,c) of (min(r,fr_above(rd)) <= r <= max(r,fr_below(rd)))` where fr_above/fr_below are the nearest full rows. This can be computed with ArgMax/Where instead of propagation.

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type parameter (T) of Optype (Sub) bound to different types (tensor(float) and tensor(int64) in node (safe_name_522)."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type parameter (T) of Optype (Sub) bound to different types (tensor(float) and tensor(int64) in node (safe_name_522).
- 2. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(bool)' of input parameter (safe_name_527) of operator (Max) in node (safe_name_528) is invalid.
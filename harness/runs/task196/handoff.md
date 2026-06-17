# Handoff — task196

solved: False

## Synthesis

# Handoff — task196

## Rule (VERIFIED 266/266 via check_rule)
Recolor color-1 cells that are part of a rectangular hollow border to color 3. A rectangular hollow border is a connected component where the bounding box has all border cells = 1, all interior cells = 0, and bbox ≥ 3×3.

## Verified Python implementation that passes check_rule:
```python
def transform(grid):
    grid = np.array(grid, dtype=int)
    H, W = grid.shape
    is_zero = (grid == 0); is_one = (grid == 1)
    # Flood fill from boundary through 0-cells
    exterior = np.zeros((H, W), dtype=bool)
    exterior[0, :] = is_zero[0, :]; exterior[H-1, :] = is_zero[H-1, :]
    exterior[:, 0] |= is_zero[:, 0]; exterior[:, W-1] |= is_zero[:, W-1]
    for _ in range(max(H, W)):
        new_ext = exterior.copy()
        new_ext[1:, :] |= exterior[:-1, :]; new_ext[:-1, :] |= exterior[1:, :]
        new_ext[:, 1:] |= exterior[:, :-1]; new_ext[:, :-1] |= exterior[:, 1:]
        new_ext &= is_zero
        if np.array_equal(new_ext, exterior): break
        exterior = new_ext
    interior_0 = is_zero & ~exterior
    # Count 4-connected 1-neighbors
    nc = np.zeros((H, W), dtype=int)
    nc[1:, :] += is_one[:-1, :].astype(int); nc[:-1, :] += is_one[1:, :].astype(int)
    nc[:, 1:] += is_one[:, :-1].astype(int); nc[:, :-1] += is_one[:, 1:].astype(int)
    has_2 = is_one & (nc == 2)
    # Dilate interior_0 by 3x3 (includes diagonal)
    dilated = np.zeros((H, W), dtype=bool)
    for dr in range(-1, 2):
        for dc in range(-1, 2):
            r0 = max(0,-dr); r1 = H-max(0,dr); r0d = max(0,dr)
            c0 = max(0,-dc); c1 = W-max(0,dc); c0d = max(0,dc)
            dilated[r0d:r0d+r1-r0, c0d:c0d+c1-c0] |= interior_0[r0:r1, c0:c1]
    mask = has_2 & dilated
    output = grid.copy(); output[mask] = 3
    return output.tolist()
```

## What I tried for ONNX graph:
1. **Full flood-fill ONNX spec** (15 iters MaxPool(3x3)+Mul, ~62 nodes): Failed compilation — `Cast` output was `tensor(bool)` and fed into `Mul` which expects float. The fix: wrap `Cast` outputs with a float identity or use `Where` instead of `Mul` for bool masks.

2. **Local-only approaches** (no flood fill): Failed check_rule.
   - "reached from all 4 directions" (cumulative OR along rows/cols): 202/266 — false positives where distant 1-cells in same row/col make interior_0 detection wrong.
   - Corner/edge propagation: 68/266 — too restrictive, misses many valid rectangles.

## Closest partial
The flood-fill approach IS correct (266/266) and the ONNX spec was nearly compiling. The ONLY compilation error was a type mismatch: `Cast(BOOL→FLOAT)` with `to=1` was being interpreted wrong. The fix: either use `Where(bool_mask, float_val, 0)` instead of `Mul(Cast(mask), float_val)`, or ensure all `Mul` inputs are float.

## Concrete next steps (should take <10 minutes):
1. **Fix the type error**: Replace all `Mul` of `Cast(bool->float)` masks with float values. The issue: `Cast` with `to=1` (FLOAT) may not work correctly in opset-10. Instead use `Where(condition, value_if_true, value_if_false)` which natively handles bool conditions. OR: cast to `to=1` (FLOAT=1) but verify with op_help("Cast") that the attribute is correct — it might be `to=TensorProto.FLOAT=1` which should work.

2. **Alternatively, reduce intermediates**: The spec has ~15 MaxPool+Mul pairs for flood fill = 30 intermediates × 3600B = 108KB. This will exceed 32241 cost. To beat 32241, consider:
   - Using fewer flood-fill iterations (check if 10 suffices for 30x30)
   - Combining the final output construction more efficiently
   - OR accepting that this rule genuinely needs ~100KB and the current 32241 solution uses a different (cheaper) approach

3. **If cost is too high with flood fill**: The 32241 solution reportedly uses "8 Conv filters detect corner/edge connectivity; Where chain selects closed-rectangle cells; Sub+Mul+Sum scores completeness per blob." Try to reverse-engineer this local approach — it avoids flood fill entirely.


## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(bool)' of input parameter (safe_name_53) of operator (Mul) in node (safe_name_55) is invalid.", "hint": "The graph failed ONNX validation. Check each op's exact opset-10 input/attribute layout with op_help('<Op>') \u2014 a common cause is passing as an attribute something opset-10 wants as an input."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Duplicate node id 'nc_minus2'.
- 2. compile_score: ready=False cost=None err=Graph must have exactly one Output node (found 0).
- 3. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(bool)' of input parameter (safe_name_53) of operator (Mul) in node (safe_name_55) is invalid.
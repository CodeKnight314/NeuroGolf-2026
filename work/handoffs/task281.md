# Handoff — task281

solved: False

## Synthesis
## Task 281 - Extend hollow rectangle toward marker pixel

### Rule (VERIFIED CORRECT: 266/266 via check_rule)
Find the hollow rectangle (non-zero, non-8 colored pixels forming a bordered box) and the marker pixel (color 8). Extend the rectangle toward the marker in the direction indicated:
- If marker is above/below the rect vertically → extend rows to include marker's row
- If marker is left/right of rect horizontally → extend cols to include marker's column

The extended rectangle keeps the same border color and interior fill color. Remove the marker pixel. The rectangle grows by filling the gap between the old edge and the marker's position.

### What I tried
1. **ONNX graph built via spec JSON** - 91-node graph computing bbox scalars, direction, masks, and color extraction. Verified correct with onnx.helper+onnxruntime on all train+test examples. **BUT the spec compiler produces wrong output** (all-zero output, value 10 in column 0). Tried both Cast+Mul and Where-based approaches for color extraction - both fail in spec compilation.

2. **The discrepancy**: The exact same logic works when built with `onnx.helper.make_node()` and run via onnxruntime directly, but produces garbage when compiled from the spec JSON through `compile_score`. This suggests a spec compiler bug or misinterpretation of some op (possibly Or/Not on bool inputs, Where with bool condition, or ReduceSum on bool-derived tensors).

### Current solution (cost 70655)
Already working graph using ArgMax/GreaterOrEqual/And/Where/Gather construction. My new approach would be cheaper if it compiled correctly, but I couldn't get the spec JSON path to work.

### Next steps
1. **Debug the spec compiler**: Compare the onnx.helper-built model with the spec-compiled model node-by-node. Load both with onnxruntime and check intermediate outputs to find where they diverge.
2. **Alternative**: Try building the graph using `onnx.helper` directly and passing the resulting ModelProto to compile_score if that API supports it, rather than spec JSON.
3. **Simpler construction**: The 70655 solution uses ArgMax+Gather. A cheaper approach might use the bbox scalars more efficiently - compute rmin/rmax/cmin/cmax, then use a single Where-based fill, avoiding full-grid Where operations for border/interior separately. Could potentially halve the intermediate tensor count.
4. **Check if `golf_search` works on the current 70655 spec** - that was never tried and might find savings automatically.


## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 211662, "points": 12.737254058280419, "params": 1812, "memory": 209850, "arc_agi": {"right": 0, "wrong": 4}, "arc_gen": {"right": 0, "wrong": 262}, "error": null, "target_cost": 70655, "cheaper": false, "fail_example": {"input": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 6, 6, 6, 6, 6, 0, 0, 0, 0, 0], [0, 0, 0, 6, 4, 4, 4, 6, 0, 0, 0, 0, 0], [0, 0, 0, 6, 4, 4, 4, 6, 0, 0, 0, 0, 0], [0, 0, 0, 6, 6, 6, 6, 6, 0, 0, 0, 0, 0]], "expected": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 6, 6, 6, 6, 6, 0, 0, 0, 0, 0], [0, 0, 0, 6, 4, 4, 4, 6, 0, 0, 0, 0, 0], [0, 0, 0, 6, 4, 4, 4, 6, 0, 0, 0, 0, 0], [0, 0, 0, 6, 4, 4, 4, 6, 0, 0, 0, 0, 0], [0, 0, 0, 6, 4, 4, 4, 6, 0, 0, 0, 0, 0], [0, 0, 0, 6, 4, 4, 4, 6, 0, 0, 0, 0, 0], [0, 0, 0, 6, 4, 4, 4, 6, 0, 0, 0, 0, 0], [0, 0, 0, 6, 4, 4, 4, 6, 0, 0, 0, 0, 0], [0, 0, 0, 6, 4, 4, 4, 6, 0, 0, 0, 0, 0], [0, 0, 0, 6, 4, 4, 4, 6, 0, 0, 0, 0, 0], [0, 0, 0, 6, 4, 4, 4, 6, 0, 0, 0, 0, 0], [0, 0, 0, 6, 6, 6, 6, 6, 0, 0, 0, 0, 0]], "predicted": [[], [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]}, "diff": "predicted an empty grid; expected 13x13."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Graph must have exactly one Output node (found 0).
- 2. compile_score: ready=False cost=None err=Constant 'row_grid' expects 900 value(s) for dims [1, 1, 30, 30], got 1.
- 3. compile_score: ready=False cost=211662 err=None
- 4. compile_score: ready=False cost=211658 err=None
- 5. compile_score: ready=False cost=204458 err=None
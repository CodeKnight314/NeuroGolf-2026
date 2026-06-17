# Handoff — task313

solved: False

## Synthesis
## Task 313 - Checkerboard Pattern Extension

### Verified Rule (266/266 via check_rule)
```python
def transform(grid):
    g = np.array(grid)
    bg = g[-1, -1]
    pattern_colors = []
    for v in g[0]:
        if v != bg and v not in pattern_colors:
            pattern_colors.append(int(v))
    period = len(pattern_colors)
    out = np.zeros_like(g)
    for r in range(g.shape[0]):
        for c in range(g.shape[1]):
            idx = (r % 2 + c + 1) % period
            out[r, c] = pattern_colors[idx]
    return out.tolist()
```
**Rule:** Find ordered distinct non-background colors from row 0. Output at (r,c) = pattern_colors[(r%2 + c + 1) % period]. Background is bottom-right corner color. Period is 2 or 3.

### What I Tried
1. **Direct ONNX construction** via onnx.helper (opset 14) - failed with ORT broadcasting bugs when ops have mismatched shapes like (1,1,1,1) * (1,10,30,30).
2. **JSON spec format** with Where/Mul to select between period-2 and period-3 outputs - same broadcasting failures.
3. **Identity matrix Gather** for one-hot encoding (replacing 30 Sub/Abs/Less ops with 1 Gather) - elegant but hit Gather bounds error because slot values exceeded pattern length.

### Key Bug in Last Attempt
The Gather "indices element out of data bounds, idx=1 must be within range [-1,0]" means the pattern vector [fr0, fr1] (shape 1,1,1,2 on axis 3) is being indexed with slot_p2 values of 0 or 1, but Gather sees only 1 element. The issue: Concat of two (1,1,1,1) tensors along axis=3 should give (1,1,1,2), but the Concat may not be working as expected.

### Concrete Next Steps
1. **Debug the Concat shape**: Verify fr0, fr1, fr2 are each (1,1,1,1) after Slice. Their Concat along axis 3 should give (1,1,1,3). The Gather on axis 3 with indices in {0,1,2} should work.
2. **Fix broadcasting**: Use Reshape to expand scalars to (1,10,1,1) BEFORE Mul (this worked in my last attempt for the final selection, but the upstream Gather was broken).
3. **Simplest working approach**: Skip the identity-matrix one-hot trick for now. Go back to the brute-force 30-op one-hot (10× Sub+Abs+Less) which is proven to work in other tasks. It costs more memory but at least compiles. The full-grid intermediates are ~1MB but still potentially cheaper than 62782.
4. **Alternative cheap approach**: Use the Expand op to broadcast the (1,1,1,1) is_p2 bool to (1,1,30,30) before Where. The key is getting shape annotations right for the compiler.

### Current Best
- Rule: verified correct (266/266)
- Graph: NOT compiling yet due to ONNX broadcasting/shape inference issues
- Target: beat cost 62782

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_34) Op (Mul) [ShapeInferenceError] Incompatible dimensions"}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=None err=Graph must have exactly one Output node (found 0).
- 3. compile_score: ready=False cost=None err=Constant 'slot_p2' expects 900 value(s) for dims [1, 1, 30, 30], got 1.
- 4. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_34) Op (Mul) [ShapeInferenceError] Incompatible dimensions
- 5. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_26) Op (Where) [ShapeInferenceError] Incompatible dimensions
- 6. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (output) Op (Where) [ShapeInferenceError] Incompatible dimensions
- 7. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_44) Op (Mul) [ShapeInferenceError] Incompatible dimensions
- 8. compile_score: ready=False cost=None err=onnxruntime.capi.onnxruntime_pybind11_state.InvalidArgument: [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Non-zero status code returned while running Gather node. Name:'safe_name_34' Status Message: indices element out of data bounds, idx=1 must be within the inclusive range [-1,0]
# Handoff — task238

solved: False

## Synthesis
## Task 238 — Handoff

### Rule (VERIFIED CORRECT: check_rule 266/266 all_match=true)
Each input has a **frame** (rectangle border of 4 non-zero non-8 colors) and a **cross** (color 8 pattern). Output = crop to frame bbox, overlay cross in interior with **nearest-edge coloring**:

1. Find frame bbox (non-zero, non-8 cells) → output size fh×fw
2. Find cross bbox (color 8 cells) → ch×cw
3. **Cross fits** (ch ≤ fh-2 AND cw ≤ fw-2): For each cross pixel at output position (r,c), compute distances d_top=r, d_bot=fh-1-r, d_left=c, d_right=fw-1-c. **Tie** (min-dist count > 1) → color 8. **Unique closest** → that edge's color (top→top_edge_color, etc.)
4. **Cross doesn't fit**: Fill entire interior with nearest-edge color (priority: top>bottom>left>right for ties)

Cross pixels are placed at output positions (1+r, 1+c) for each (r,c) in the cross pattern.

### Previous build attempt
A 268-node opset-10 JSON spec was built. It failed with:
- **Cycle/unreachable nodes** error (4 unreachable constants: nine, oh_shape, one_i, zero)
- **Reshape dimension error**: node `cidx_1d` tries to Reshape a (1,1,30,30) tensor (the `cidx_i` output) to shape [1]. The `cidx_i` is a Cast of `cidx_safe2` which is Min of cross-index computation — it has shape (1,1,30,30) not a scalar.
- **Type mismatch**: ArgMax returns int64, used in float Sub without Cast
- After fixing oh10_900 dims from [2] to [3]: compiled but still has wrong outputs (0% arc_gen) due to the Reshape bug making the Gather index computation wrong

### Root cause of failure
The cross-positioning logic (Gather with computed indices) has a Reshape bug where a full-grid tensor is reshaped to a scalar. The `cidx` computation path needs fixing: `cidx_i` should be (1,1,1,1) scalar for indexing, but it's computed as (1,1,30,30) full-grid.

### Architecture of the existing spec
- **Frame/cross detection**: Slice channels 1-7,9 for frame; channel 8 for cross. ReduceSum projections → ArgMax for bbox coordinates
- **Spatial masks**: is_frame, is_boundary, is_interior via coordinate comparisons  
- **Cross overlay**: MatMul-like index computation mapping cross pixels to output positions via Gather
- **Edge color lookup**: Gather frame border rows/cols → ArgMax for color index
- **Distance/nearest-edge**: Compute 4 distances, find min, check tie (count>1), select edge color
- **One-hot output**: 10 comparisons + Concat

### Concrete next steps
1. **Fix the Reshape bug**: The `cidx_i`→`cidx_1d` Reshape should not exist — `cidx_i` needs to stay at (1,1,30,30) for the Gather to work. The index used for Gather should be a flat 1D index, so the path `cidx2→cidx_f→cidx_safe→cidx_safe2→cidx_i→cidx_1d` needs to produce a 1D tensor of indices for axis-2 (row) and axis-3 (col) Gathers separately.
2. **Simpler alternative**: Rather than the complex MatMul cross-mapping, use Pad+Slice to shift the cross occupancy grid by (cr0-fr0-1, cc0-fc0-1), then AND with is_interior. This avoids the Gather index computation entirely.
3. **Build ONNX with onnx.helper** in run_python for faster iteration than JSON spec editing.
4. **Memory budget**: Each (1,10,30,30) intermediate costs 36KB. Target cost <64K means ≤1 large intermediate. Work in (1,1,30,30) for masks/indices, only produce (1,10,30,30) as final output via Concat of 10 (1,1,30,30) one-hot slices.

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 434601, "points": 12.017816352231774, "params": 136, "memory": 434465, "arc_agi": {"right": 0, "wrong": 4}, "arc_gen": {"right": 0, "wrong": 262}, "error": "onnxruntime.capi.onnxruntime_pybind11_state.RuntimeException: [ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : Non-zero status code returned while running Reshape node. Name:'safe_name_222' Status Message: /Users/runner/work/1/s/onnxruntime/core/providers/cpu/tensor/reshape_helper.h:47 onnxruntime::ReshapeHelper::ReshapeHelper(const TensorShape &, TensorShapeVector &, bool) input_shape_size == size was false. The input tensor cannot be reshaped to the requested shape. Input shape:{1,1,30,30}, requested shape:{1}", "target_cost": 64352, "cheaper": false}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=434601 err=onnxruntime.capi.onnxruntime_pybind11_state.RuntimeException: [ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : Non-zero status code returned while running Reshape node. Name:'safe_name_222' Status Message: /Users/runner/work/1/s/onnxruntime/core/providers/cpu/tensor/reshape_helper.h:47 onnxruntime::ReshapeHelper::ReshapeHelper(const TensorShape &, TensorShapeVector &, bool) input_shape_size == size was false. The input tensor cannot be reshaped to the requested shape. Input shape:{1,1,30,30}, requested shape:{1}
- 2. compile_score: ready=False cost=434601 err=onnxruntime.capi.onnxruntime_pybind11_state.RuntimeException: [ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : Non-zero status code returned while running Reshape node. Name:'safe_name_222' Status Message: /Users/runner/work/1/s/onnxruntime/core/providers/cpu/tensor/reshape_helper.h:47 onnxruntime::ReshapeHelper::ReshapeHelper(const TensorShape &, TensorShapeVector &, bool) input_shape_size == size was false. The input tensor cannot be reshaped to the requested shape. Input shape:{1,1,30,30}, requested shape:{1}
# Handoff — task035

solved: False

## Synthesis

## Task 035 - NeuroGolf Optimization

### Rule (VERIFIED 266/266 via check_rule)
For each edge cell of the gray (8) rectangle, project the nearest aligned colored pixel's color onto it:
- **Top edge** (r1, c) for c in [c1,c2]: scan column c upward from r1, find nearest row with a non-black/non-gray pixel, copy that color to (r1,c)
- **Bottom edge** (r2, c): scan column c downward from r2
- **Left edge** (r, c1) for r in [r1,r2]: scan row r leftward from c1
- **Right edge** (r, c2): scan row r rightward from c2
If no colored pixel found in a direction, keep the gray color. All other cells unchanged.

### Current cost: 15363. Target: beat this.

### What I built and its issues
Built a full ONNX graph with: bbox detection (ArgMax/ReduceMax on ch8), 4 direction scores (colored * weight * dir_mask), ArgMax to find nearest index, mask+ReduceSum to extract projected color, edge masks, Where assembly. ~117 ops, 14 inits.

**Two bugs encountered:**
1. Variable reassignment bug in Python helpers (e.g., `d = N(); op(d, "Abs", [d])` — self-reference). Fixed.
2. **Current blocker**: Squeeze op error — "Dimension of input 2 must be 1 instead of 30" on r1s/r2s squeeze. The ArgMax output shape isn't what I expected. Likely the ArgMax output on a (1,1,30,30) tensor with axis=2 doesn't produce the dims I assumed. Need to debug actual ArgMax output shape with `op_help("ArgMax")`.

### Key cost concern
My approach creates ~10 full-grid (1,10,30,30)=36KB intermediates (the 4 direction mask*input products, 4 projected color arrays, and proj_sum). Total will be ~150KB+ — far above 15363. 

### Possible cheaper approaches to try
1. **Slice+Concat assembly**: Instead of computing projected colors on full grid, slice the input into row bands, replace only edge rows with small projected-color tensors, concat back. Total intermediates ≈ input size (36KB) + small edge tensors.
2. **Gather-based**: Reshape input to (1,10,900), compute flat_idx = r*30+c for each edge cell, use Gather to extract colors. Very few intermediates but complex index computation.
3. **Single Conv approach**: The playbook suggests "Single-op whole-task solutions exist" — try a 30x30 depthwise conv or similar. Unlikely for this task but worth a quick try.
4. **Reduce the intermediate count**: The 4 `in * mask` products (each 1,10,30,30) are the killers. Could avoid them by computing color_index = ReduceMax(arange(10)*input, axis=1) once (1,1,30,30=3.6KB), then using color_index*mask (1,1,30,30) per direction, then ReduceMax to get projected color index. Total for 4 directions: ~30KB instead of 150KB.

### Next steps
1. Fix the Squeeze dimension error by checking actual ArgMax output shapes
2. Rebuild using the color_index approach to avoid (1,10,30,30) intermediates
3. Or try the Slice+Concat assembly approach which avoids full-grid intermediates entirely
4. Run compile_score, then golf_search to auto-optimize


## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(float)' of input parameter (safe_name_8) of operator (Slice) in node (safe_name_14) is invalid.", "hint": "opset-10 Slice takes starts/ends/axes/steps as INT64 INPUTS, not attributes. See op_help('Slice')."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=None err=Graph has a cycle or unreachable nodes: ['n31', 'n32', 'n34', 'n35', 'n37', 'n38', 'n40', 'n41', 'n52', 'n53', 'n54', 'n55', 'n56', 'n57', 'n58', 'n59', 'n65', 'n66', 'n67', 'n68', 'n72', 'n78', 'n79', 'n80', 'n81', 'n85', 'n91', 'n92', 'n93', 'n94', 'n98', 'n104', 'n105', 'n106', 'n107', 'n111', 'n112', 'n113', 'n114', 'n115', 'n116', 'n117']
- 3. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(float)' of input parameter (safe_name_8) of operator (Slice) in node (safe_name_14) is invalid.
- 4. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_37) Op (Squeeze) [ShapeInferenceError] Dimension of input 2 must be 1 instead of 30
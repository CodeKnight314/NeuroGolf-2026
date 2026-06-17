# Handoff — task340

solved: False

## Synthesis
## Task 340 - Verified Rule

**Rule (verified all_match on 266 examples):**
1. Border colors: T=g[0,1], B=g[H-1,1], L=g[1,0], R=g[1,W-1]
2. Clear ALL interior non-bg pixels (rows 1..H-2, cols 1..W-2 where value≠0)
3. For each row r in 1..H-2: if ANY interior pixel in that row has color L → set (r,1)=L
4. For each row r in 1..H-2: if ANY interior pixel in that row has color R → set (r,W-2)=R
5. For each col c in 1..W-2: if ANY interior pixel in that column has color T → set (1,c)=T
6. For each col c in 1..W-2: if ANY interior pixel in that column has color B → set (H-2,c)=B

**Graph construction approach (partially implemented, needs debugging):**

Core idea: work on full 30×30 one-hot (1,10,30,30). Compute interior_mask and border_mask, then build 4 wall tensors additively.

**Key data structures:**
- `maxC = ReduceMax(in, axis=1, keepdims=1)` → grid mask (1,1,30,30)
- Interior mask: use ArgMax on maxC to find r0,r1,c0,c0, then `intM = (R>r0)&(R<r1)&(C>c0)&(C<c1)&(ch0<0.5)` — this correctly excludes border rows/cols AND background pixels. Uses small constants (arange, boundary scalars) with broadcasting.
- `border = X * (maxC - intM)` — keeps only border pixels, zeros interior+padding

**Wall construction (per wall):**
- Presence signal: `ReduceMax(X * intM, axis=reduce_axis)` on a SLICE of the relevant column/row → produces (1,10,1,1) per-color presence scalar. E.g., for top wall: `cpT = ReduceMax(Xint[:,:,1:H-1,:], axis=3, keepdims=True)` — checks ALL interior rows, not just row 1. This was my critical bug: I was checking only row 1 instead of all interior rows.
- Column mask: e.g., `cmL[col1] = 1, rest=0` → (1,1,1,30) places at wall column
- Color tile: `tile(X[:,:,:,0:1], [1,1,1,30])` = col 0 color tiled across all cols → (1,10,30,30)
- Wall output: `wL = rpL * cmL * tLC * intM` — presence × col-mask × color × interior

**Remaining issue:** My numpy simulation was incorrectly computing the presence signal. The `ReduceMax` over axis 3 (cols) on `Xint[:,:,1:2,:]` only checks row 1, but should check ALL interior rows. Fix: instead of slicing row 1, reduce over ALL interior rows. In the graph, this means `ReduceMax(Xint, axis=2)` then Slice the result at the wall row position, OR use the full interior range. E.g., for top wall: `cpT = ReduceMax(X * intM, axis=3, keepdims=True)` → (1,10,30,1), then tile to (1,10,30,30) and multiply by row-1 mask.

**Cost target:** Current solution costs 49142. The graph has many (1,10,30,30)=36K intermediates. Use fp16, reduce walls to small tensors before tiling, and name final node `output` for 0 memory on last op.

**Prior solution (cost 49142):** Uses ReduceSum+Equal to detect stray pixels matching border colors, ArgMax picks dominant axis, Where+OneHot+Pad repositions pixels. Build script is at adopt_path in lab directory.

**Next steps:** Build the graph with correct presence computation (reduce over ALL interior rows/cols, not just adjacent one). Start with the additive approach (border + 4 walls), verify with compile_score's diff output.

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_53) Op (Tile) [ShapeInferenceError] 'Repeats' input has incorrect number of values. The number of values in 'repeats' must be equal to the number of input dimensions."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_53) Op (Tile) [ShapeInferenceError] 'Repeats' input has incorrect number of values. The number of values in 'repeats' must be equal to the number of input dimensions.
- 2. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(float)' of input parameter (safe_name_22) of operator (Where) in node (safe_name_23) is invalid.
- 3. compile_score: ready=False cost=954134 err=None
- 4. compile_score: ready=False cost=943816 err=None
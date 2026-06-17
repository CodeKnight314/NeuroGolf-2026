# Handoff — task032

solved: False

## Synthesis
## Task 032: Column Gravity (compact non-zeros to bottom per column, preserving order)

### Rule (VERIFIED 266/266 via check_rule)
Column-wise gravity: for each column, non-zero elements fall to the bottom preserving their top-to-bottom order. Example: column [4,0,4,1] → [0,0,4,1]. Grid size preserved; background (0) fills vacated cells. Works on rectangular grids of any size up to 30x30.

### What I tried
1. **ONNX helper approach (opset 11)** — Built a working graph using CumSum (prefix sum) + ScatterElements (scatter to computed positions). **Works correctly** (verified locally on all 4 train examples via onnxruntime). BUT: ScatterElements and CumSum are NOT in opset-10, so the spec compiler rejects them.

2. **Spec compiler approach (opset-10 only)** — CumSum, ScatterElements, ScatterND all rejected. ALLOWED_OPS are: Abs, Add, And, ArgMax, ArgMin, AveragePool, Cast, Clip, Concat, Conv, ConvTranspose, DepthToSpace, Div, Equal, Expand, Gather, Greater, Identity, Less, MatMul, Max, MaxPool, Min, Mul, Neg, Not, Or, Pad, ReduceMax, ReduceMean, ReduceMin, ReduceSum, Relu, Reshape, Resize, Sign, Slice, SpaceToDepth, Squeeze, Sub, Sum, Tile, Transpose, Unsqueeze, Where, Xor.

3. **MatMul prefix-sum + Gather scatter** — Lower-triangular matrix multiply for prefix sum replaces CumSum. But Gather on axis=2 uses same index for ALL columns (can't do per-column indexing). GatherND not in opset-10.

4. **Iterative gravity (shift-by-1 × N iterations)** — Each iteration: detect empty-below cells, move elements down. ~5 ops per iteration × 29 iterations = ~145 ops, ~145KB intermediates. Way too expensive (target is <3405 cost).

5. **3D permutation matrix approach** — Build (30,30,30) indicator tensor, then batched MatMul. 108KB per 3D tensor × several = too expensive.

### Key blocker
The spec compiler only supports opset-10, which lacks ScatterElements (needed for data-dependent scatter) and CumSum (needed for prefix sum). The current solution at cost 3405 was compiled via a different path (src=None suggests direct onnx.helper, not spec compiler).

### Cheapest local working solution
My ONNX model (built with onnx.helper, opset 11) uses CumSum + ScatterElements and works correctly. Cost estimate: params=120K (zeros_init) + ~80K intermediates = ~200K. This is MORE than the current 3405.

### Concrete next steps for another model
1. **Try using onnx.helper to build a cheaper model** that avoids the large zeros_init constant. Possible: use Conv (weight matrix as permutation operator for fixed-size grids) or reshape approach.
2. **Investigate how the current 3405-cost solution was compiled** — it may use a non-spec path. Check if there's a way to submit raw .onnx files.
3. **Consider if Conv can approximate the scatter** — a carefully weighted depthwise Conv might achieve gravity for the specific grid sizes used in the benchmark, but this risks not generalizing.
4. **Check if the task can be decomposed** — maybe gravity per column can be done with a single Gather by transposing columns to rows and using a fixed permutation for small grids.
5. **The MatMul approach might work if cost is measured differently** — try submitting the MatMul+ScatterElements spec via onnx.helper path rather than spec compiler.

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Graph must have exactly one Output node (found 0).
- 2. compile_score: ready=False cost=None err=Node 'cumrank' uses unknown op 'CumSum'.
- 3. compile_score: ready=False cost=None err=Node 'scatter' uses unknown op 'ScatterElements'.
- 4. compile_score: ready=False cost=None err=Node 'sc' uses unknown op 'ScatterElements'.
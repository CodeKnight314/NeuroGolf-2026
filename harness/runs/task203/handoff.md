# Handoff — task203

solved: False

## Synthesis
## Task 203 — Concentric Ring Color Reversal

### Rule (VERIFIED CORRECT: 267/267 examples)
Each cell's output color = input color from the symmetric ring. Cell at ring d gets color from ring (K-1-d), where K = number of concentric rings = (grid_size+1)//2. Grids are always square, top-left aligned, with N concentric rings each having a uniform color.

### Approaches Tried & Outcomes

**Attempt 1: Fixed ring_index constant (30×30 grid)**
- Precomputed ring_index = min(r, 29-r, c, 29-c) as (1,1,30,30) constant
- Used MatMul with (15,900) ring_selector to get ring_colors (15,10), then Gather with reversed_ring index
- **FAILED**: Ring index was computed for the 30×30 grid, not the actual grid. For a 14×14 grid, cell (1,13) has 30×30 ring=1 but actual ring=0. All cells got wrong colors (output was all-8s).
- Cost: 242KB, 0 arc-agi correct.

**Attempt 2: Dynamic ring_index + diagonal cell extraction (CURRENT)**
- Computes N from input: grid_occ → grid_rows → ReduceSum → N
- ring_r = min(r, N-1-r), ring_c = min(c, N-1-c), ring_index = min(ring_r, ring_c)
- max_ring from masked ring_r, reversed_ring = max_ring - ring_index
- Extracts 15 diagonal cells (d,d) via Slice, Gather with reversed_ring
- **FAILED at runtime**: Gather index out of bounds — reversed_ring can be 15 for out-of-grid cells (e.g., ring_index=-1 → reversed=7+1=8 is fine, but ring_index=0 outside grid → reversed=max_ring which is valid, yet some edge case gives 15)
- The bug: for cells outside the grid but with ring_index=0 in the 30×30 sense, reversed_ring = max_ring (valid index, but wrong — should be masked to 0). The Mul with grid_occ handles masking but Gather still fails when reversed_ring=15.
- Fix needed: Clip reversed_ring to [0, 14] BEFORE Gather, OR add a 16th zero diagonal entry and clip to [0, 15].

### Concrete Next Steps
1. **Fix the bounds error**: Add `Clip(rev_ring, 0, 14)` before Cast-to-int64, OR add a 16th zero diagonal entry and Clip to [0,15]. The issue is that for out-of-grid cells, ring_index could be 0 (not negative!) because min(r, 29-r, c, 29-c) ≥ 0 always. So reversed_ring = max_ring - 0 = max_ring (valid index), which maps to the innermost ring's color — wrong but doesn't crash. The crash at idx=15 suggests some cell has reversed_ring=15, meaning ring_index = max_ring - 15. For max_ring=6 (14×14 grid): ring_index = -9. This happens for cells far from the grid where N-1-r is very negative.

   **Simplest fix**: `Clip(rev_ring, 0, 14)` after the Max computation. Then add a 16th zero row to diagonal so any clipped-to-14 values still work, OR just clip to [0, max_ring] range which is always valid.

2. **Cost optimization**: Current approach has ~70KB memory. To beat 44KB target, consider:
   - Work in float16 to halve intermediate sizes
   - Merge ring_r computation (only 1D, tiny) with ring_c
   - Avoid the 15 Slice ops for diagonal — instead extract diagonal using row/col coord indexing
   - Consider if a single Conv can achieve the channel permutation

3. **Alternative cheap approach**: Since the transformation is a channel permutation (10×10 matrix), if we can compute the permutation matrix from the input cheaply, a single MatMul(input_flat, perm) → output_flat would cost only ~36KB intermediate + tiny perm matrix. The permutation depends on which ring each color occupies and K (reversal depth).


## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 242462, "points": 12.601399723950141, "params": 14422, "memory": 228040, "arc_agi": {"right": 0, "wrong": 5}, "arc_gen": {"right": 0, "wrong": 262}, "error": null, "target_cost": 44488, "cheaper": false, "fail_example": {"input": [[8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], [8, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 8], [8, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 2, 8], [8, 2, 4, 3, 3, 3, 3, 3, 3, 3, 3, 4, 2, 8], [8, 2, 4, 3, 7, 7, 7, 7, 7, 7, 3, 4, 2, 8], [8, 2, 4, 3, 7, 6, 6, 6, 6, 7, 3, 4, 2, 8], [8, 2, 4, 3, 7, 6, 5, 5, 6, 7, 3, 4, 2, 8], [8, 2, 4, 3, 7, 6, 5, 5, 6, 7, 3, 4, 2, 8], [8, 2, 4, 3, 7, 6, 6, 6, 6, 7, 3, 4, 2, 8], [8, 2, 4, 3, 7, 7, 7, 7, 7, 7, 3, 4, 2, 8], [8, 2, 4, 3, 3, 3, 3, 3, 3, 3, 3, 4, 2, 8], [8, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 2, 8], [8, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 8], [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8]], "expected": [[5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5], [5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5], [5, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 5], [5, 6, 7, 3, 3, 3, 3, 3, 3, 3, 3, 7, 6, 5], [5, 6, 7, 3, 4, 4, 4, 4, 4, 4, 3, 7, 6, 5], [5, 6, 7, 3, 4, 2, 2, 2, 2, 4, 3, 7, 6, 5], [5, 6, 7, 3, 4, 2, 8, 8, 2, 4, 3, 7, 6, 5], [5, 6, 7, 3, 4, 2, 8, 8, 2, 4, 3, 7, 6, 5], [5, 6, 7, 3, 4, 2, 2, 2, 2, 4, 3, 7, 6, 5], [5, 6, 7, 3, 4, 4, 4, 4, 4, 4, 3, 7, 6, 5], [5, 6, 7, 3, 3, 3, 3, 3, 3, 3, 3, 7, 6, 5], [5, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 5], [5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5], [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5]], "predicted": [[8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8]]}, "diff": "cell(0,0) expected 5, got 8; cell(0,1) expected 5, got 8; cell(0,2) expected 5, got 8; cell(0,3) expected 5, got 8; cell(0,4) expected 5, got 8; ...192 cells differ in the overlapping region"}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=242462 err=None
- 3. compile_score: ready=False cost=None err=Duplicate node id 'axes'.
- 4. compile_score: ready=False cost=None err=onnxruntime.capi.onnxruntime_pybind11_state.InvalidArgument: [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Non-zero status code returned while running Gather node. Name:'safe_name_67' Status Message: indices element out of data bounds, idx=15 must be within the inclusive range [-15,14]
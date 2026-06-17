# Handoff — task218

solved: False

## Synthesis
## Task 218: Grid Block Downsampling (cost 16484, need cheaper)

### Verified Rule (266/266 match)
Input is a grid of rectangular solid-color blocks. Output is a small grid (max 3×3) where each cell is the color of the corresponding block. Detect row/col color transitions (where adjacent cells differ and both are non-zero) to find block boundaries, then sample the top-left color of each block.

### Current Solution (cost 16484)
Uses opset 11 (CumSum) built via onnx.helper. The spec compiler (compile_score) only supports opset-10, so this was built and tested via evaluate() but can't go through compile_score. It uses: Conv→Slice→ReduceSum→Greater→Sub+Mul(squared diff for transitions)→CumSum→Equal+Where→ArgMax→GatherND→OneHot+Concat.

### What I Tried This Session
1. Verified the rule with check_rule (266/266 ✓)
2. Spent excessive turns analyzing approaches without building anything
3. Identified key cost drivers: (1,1,29,30) intermediates for transition detection (~3480B each, need ~12 total = ~42KB)
4. Identified that opset-10 lacks CumSum, requiring MatMul with lower-triangular matrix for prefix sums

### Concrete Next Steps for Another Model
1. **Build with onnx.helper (opset 14)** since the live grader accepts it. Test with evaluate(). The current 16484 solution was submitted this way.
2. **Cheaper construction approach:**
   - 1×1 Conv for color_id: `weight=[0,1,...,9]` → (1,1,30,30)
   - 2-output-channel Conv for (color_diff, occ_sum) in ONE op: `weight shape (2,10,2,1)` → (1,2,29,30)
   - Split → abs_diff × occ_sum → ReduceMax per row → row_has_trans (1,1,29,1)
   - Same for columns with (1,1,30,29)
   - Prefix sum via MatMul with lower-triangular L matrix (no CumSum needed)
   - Find up to 3 segment starts per axis using Equal + ArgMax
   - Gather colors at (row_start[i], col_start[j]) using sequential Gathers
   - OneHot + mask invalid segments + Concat → output
3. **Key optimization:** Fuse the color_diff and occ_sum into a single 2-channel Conv to save ~3480 bytes. Also consider working within bounding box (Slice to data-dependent grid region) to shrink all intermediates.
4. **Fallback:** If can't beat 16484, try submitting the existing ONNX via evaluate() path and find the submission mechanism.

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
# Handoff — task244

solved: False

## Synthesis
## Task 244 - Transformation Rule (VERIFIED 266/266)

**Rule:** The input is a grid of blocks separated by uniform-color "stripe" rows and columns (complete rows/cols of a single non-zero color). Extract the fill color of each block cell, arrange in a matrix, then FLIP HORIZONTALLY to produce the output.

Concretely:
1. Find stripe rows = rows where all cells are the same color (and that color ≠ 0)
2. Find stripe cols = cols where all cells are the same color (and that color ≠ 0)
3. Stripe rows/cols divide the grid into an (R+1)×(C+1) block grid, where R=stripe_rows, C=stripe_cols
4. Each block's fill color = the unique non-zero non-stripe color in that block (0 if block is empty)
5. Flip the block grid horizontally (reverse column order) → output

**Verified:** `check_rule` returns all_match=true on all 266 train+test+arc-gen examples. Max output is 4×4.

**ONNX Graph Attempt (failed to load):**
I built a 119-node graph via onnx.helper but hit shape errors from Gather operations. The Gather on `input[:, :, row_indices, :]` is expanding dimensions incorrectly (getting shapes like [1,10,1,1,4,1,30] instead of [1,10,4,30]). The issue is that ArgMax/Cast/broadcasting created extra singleton dims that cascaded through the graph.

**Fix needed:** The ArgMax on `is_stripe_r` (shape 1,1,30,1) with axis=2, keepdims=1 produces (1,1,1,1) int64. After Cast to float, adding ONE gives step_r (1,1,1,1). Then `a4r * step_r` where a4r is (1,1,4,1) broadcasts to (1,1,4,1) — this should be fine. The problem is likely that `rsum(cast_f(is_stripe_r), [2])` reduces axis 2 of a (1,1,30,1) tensor, giving (1,1,1,1) — then `n_brows = n_srows + ONE` is (1,1,1,1). `ls(a4r, n_brows)` with a4r=(1,1,4,1) and n_brows=(1,1,1,1) gives (1,1,4,1). Same for cols → (1,1,1,4). `and_op` of (1,1,4,1) and (1,1,1,4) should broadcast to (1,1,4,4) — this is correct.

The ACTUAL shape issue is in Gather: when `row_idx_i` has shape (1,1,4,1) and is passed to `Gather(input, idx, axis=2)`, ONNX treats idx shape (1,1,4,1) as indexing into axis=2, which creates output dims for each idx dim. **Fix: reshape row_idx_i to (4,) or (1,1,4) before Gather, and col_idx_i similarly.**

**Next steps:**
1. Use the compile_score JSON spec path instead of raw onnx.helper
2. OR fix the Gather: squeeze row_idx_i from (1,1,4,1)→(4,) and col_idx_i from (1,1,1,4)→(4,) before Gather
3. The rule is solid — just need the graph to load and compute correctly
4. Submit once compile_score returns ready:true

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
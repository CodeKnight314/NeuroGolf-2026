# Handoff — task190

solved: False

## Synthesis
# Task 190 - Handoff

## Rule (VERIFIED: 266/266 all_match via check_rule)

```python
def transform(grid):
    g = np.array(grid)
    R, C = g.shape
    # Find 2x2 blocks of same color
    block_mask = np.zeros((R, C), dtype=bool)
    block_color = 0
    for r in range(R-1):
        for c in range(C-1):
            v = g[r, c]
            if v > 0 and g[r, c+1] == v and g[r+1, c] == v and g[r+1, c+1] == v:
                block_mask[r, c] = block_mask[r, c+1] = block_mask[r+1, c] = block_mask[r+1, c+1] = True
                block_color = v
    isolated = (g == block_color) & ~block_mask
    block_pos = np.argwhere(block_mask)
    center_r, center_c = block_pos.mean(axis=0)
    out = g.copy()
    for r, c in np.argwhere(isolated):
        dr = 1 if r > center_r else -1
        dc = 1 if c > center_c else -1
        nr, nc = r + dr, c + dc
        while 0 <= nr < R and 0 <= nc < C:
            out[nr, nc] = block_color
            nr += dr
            nc += dc
    return out.tolist()
```

**Rule summary:** Find a 2×2 same-color block. Any same-color cell NOT in the block is "isolated". Each isolated cell extends diagonally AWAY from the 2×2 block center until hitting the grid boundary. All examples have exactly one color.

## What was tried
- Spent all turns on analysis without building a graph spec
- No compile_score calls were made
- The rule was verified but never translated to ONNX

## Key ONNX construction insight (untested, but should work)
The direction for each isolated cell can be determined by: which diagonal neighbor has the same color (that's toward the block), then extend in the OPPOSITE direction. Concretely:
1. `occupancy = ReduceMax(input, axes=[1])` → (1,1,30,30)
2. Isolated = nonzero AND no same-color orthogonal neighbor (use depthwise Conv with cross-kernel [[0,1,0],[1,0,1],[0,1,0]])
3. For each of 4 diagonal shifts of occupancy (Pad+Slice), check which diagonal neighbors are colored → determines extension direction per isolated cell
4. For each direction, propagate using doubling Pad+Slice (shifts by 1,2,4,8 in that diagonal) + Or chain
5. Combine all 4 direction reaches with Or
6. `Where(combined_mask, ReduceMax(input,axis=[2,3],keepdims=True), input)` → output

**Cost estimate:** ~20-30 (1,1,30,30) intermediates × 3600 bytes = ~72k-108k bytes + params. Current solution at 11204 likely uses a tighter construction (possibly detecting "tip" cells and propagating SE only with 16 Pad+Slice ops).

## Next steps
1. Build the graph spec as described above, write to spec.json, compile_score it
2. Once working, use cost_breakdown to find expensive nodes
3. Optimize: reduce intermediates, try float16, work in cropped grid region
4. Submit when cost < 11204

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
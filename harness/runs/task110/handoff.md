# Handoff — task110

solved: False

## Synthesis
## Task 110 — Handoff

### Rule (VERIFIED: 266/266 all_match)
Fill black (0) holes with the correct color from the repeating tile pattern. Each output is a perfect periodic tile; input has the same pattern with cells set to 0. The correct tile is the **smallest** (h,w) in lexicographic order (h=2..9, w=2..29) such that **all non-zero cells at each phase (r%h, c%w) agree on a single color**. Fill zeros with that phase's majority color.

Tile sizes seen: (6,6), (7,29), (8,8), (9,18). Tile sizes may not divide grid dims evenly.

### Verified Python transform
```python
def transform(grid):
    grid = np.array(grid); H,W = grid.shape; result = grid.copy(); occ = grid!=0
    for h in range(2,min(10,H+1)):
        for w in range(2,min(30,W+1)):
            row_mod = np.arange(H)[:,None]%h; col_mod = np.arange(W)[None,:]%w
            tile = np.zeros((h,w),dtype=int); consistent = True
            for i in range(h):
                if not consistent: break
                for j in range(w):
                    mask = (row_mod==i)&(col_mod==j)&occ; vals = grid[mask]
                    if len(vals)>0:
                        if np.any(vals!=vals[0]): consistent=False; break
                        tile[i,j]=vals[0]
            if consistent:
                fill = tile[row_mod,col_mod]; mask=result==0; result[mask]=fill[mask]
                return result.tolist()
    return result.tolist()
```

### What was tried and failed
1. **Separable voting (R/C Toeplitz MatMuls):** vote[k,r,c] = Σ R[|r-r'|]·C[|c-c'|]·(inp[r',c']==k). FAILS because popular colors (e.g. color 5 with 199/841 cells) accumulate more votes from wrong tile sizes than the correct color gets from the correct tile. Color 5 wins at positions where color 1 is correct.

2. **Normalized/weighted voting:** Various normalizations (1/count_k, consistency-weighted, majority-of-majorities). All fail — the fundamental issue is that wrong tile sizes create spurious correlations that overwhelm the correct tile's signal.

3. **Best-tile-by-score approach (WORKS in Python but not built as ONNX):** For each tile (h,w), compute majority at each phase via bincount, expand, count matches with non-zero cells. Select tile with most matches (ties → smallest h,w). **Verified working on all 4 examples.** This requires checking 8×28=224 tiles, each needing h×w phase computations.

### Why ONNX graph was never built
The approach that works (best-tile-by-score) requires computing majority colors for 224 candidate tiles, each with up to 9×29=261 phases. This creates a massive ONNX graph. I kept trying to find a cheaper approach (voting, weighted voting) that would be simpler to express in ONNX, but all cheaper approaches fail on this task.

### Concrete next steps for another model
1. **Build the best-tile ONNX graph directly using onnx.helper** (not the JSON spec). For each tile (h,w):
   - Compute Mod for row/col indices → phase indices
   - For each phase, use ReduceMax with non-zero mask to get majority color (works because correct tile has unanimous phases)
   - Gather to expand tile to full grid
   - Compare with input via Equal, count matches via ReduceSum
   - Weight match count by priority = 1/(h*1000+w) to select smallest consistent tile
2. **Optimization: only check tile heights 2-9, and for each height only check widths 2-29.** Total 224 tiles. Each tile needs ~h*w intermediate values.
3. **Key trick:** For the correct tile, ReduceMax of non-zero cells at each phase IS the majority (since all agree). For wrong tiles, ReduceMax may be wrong but that's fine — it causes mismatches which lower the score.
4. **Cost estimate:** ~224 tiles × ~200 phases each = lots of intermediates. Could be 200K-500K cost. Current solution is 100383 so need to beat that.
5. **Alternative cheaper approach:** Precompute the match count for each tile as a single score, then use a cascade of Where/Max operations to select the best tile. This avoids storing 224 full-grid intermediates.
6. **Another idea:** Since the correct tile is the first consistent one, and consistency = 0 mismatches, you could compute mismatches for each tile and select the one with 0 mismatches and smallest (h,w). This is equivalent but might be cheaper to implement.

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
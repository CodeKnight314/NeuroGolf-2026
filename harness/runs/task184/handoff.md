# Handoff — task184

solved: False

## Synthesis
## Task 184 - OPTIMIZE MODE (current cost 12094, need to beat it)

### Rule (VERIFIED: 266/266 all_match)
1. Find global all-zero rows → band separators
2. Find global all-zero columns → column-region separators  
3. For each (band, column-region) cell, output the dominant non-zero color (argmax of pixel counts)
4. Output is (num_bands × num_col_regions). Padding zeros outside content area.

### Key Finding
**Max bands = 3, max regions = 3** across ALL 266 examples (train+test+arc-gen). Current solution uses MAX_K=15 → massive waste.

### Current Solution Structure (64 nodes, cost 12094)
- Slice off bg channel → ReduceMax for occupancy → Greater for row_has/col_has
- Sub for is_sep = 1 - has_content
- MatMul with L_upper (30×30 lower-tri) for prefix sum → cum_bef_r/c
- Reshape cum_bef to (30,1), subtract arange(15), Abs < 0.5 → one-hot band/region masks oh_br (30,15), oh_bc (30,15)
- **temp_band = MatMul(oh_br_t (15,30), in (1,10,30,30)) → (1,10,15,30)** ← HUGE
- **count_band = MatMul(temp_band, oh_bc_f (30,15)) → (1,10,15,15)**
- ArgMax → dominant color → reassemble via two more MatMuls
- Content mask = row_has × col_has applied at end

### Optimization Approach (NOT YET COMPILED)
Rebuilt with MAX_K=6 instead of 15. Same logic. Key savings:
- oh_br/oh_bc: (30,6) instead of (30,15) 
- temp_band: (1,10,6,30) instead of (1,10,15,30) — 2.5x smaller
- count_band: (1,10,6,6) instead of (1,10,15,15) — 6.25x smaller

**Problem with attempted build**: The spec JSON generator had an issue with the L_upper initializer (900 floats) getting null values. Need to fix the spec serialization.

### Concrete Next Steps
1. Build spec JSON properly - ensure ALL initializers have values (especially L_upper 30×30=900 floats)
2. Use MAX_K=6 (observed max is 3, so 2x safety margin)
3. compile_score it — the same logic with smaller intermediates should beat 12094
4. If MAX_K=6 works, try MAX_K=5 (1.67x observed max) for further savings
5. Alternative cheaper ideas to try if MatMul approach hits floor:
   - Use Conv instead of MatMul for prefix sum
   - Try fp16 intermediates (halves memory)
   - Consider eliminating the L_upper MatMul entirely by computing band/region IDs differently

### Transform Code (verified)
```python
def transform(grid):
    inp = np.array(grid)
    H, W = inp.shape
    zero_rows = np.all(inp == 0, axis=1)
    zero_cols = np.all(inp == 0, axis=0)
    bands = []; in_band = False
    for r in range(H):
        if not zero_rows[r] and not in_band: start = r; in_band = True
        elif zero_rows[r] and in_band: bands.append((start, r-1)); in_band = False
    if in_band: bands.append((start, H-1))
    col_regions = []; in_reg = False
    for c in range(W):
        if not zero_cols[c] and not in_reg: start = c; in_reg = True
        elif zero_cols[c] and in_reg: col_regions.append((start, c-1)); in_reg = False
    if in_reg: col_regions.append((start, W-1))
    result = []
    for (rs, re) in bands:
        row = []
        for (cs, ce) in col_regions:
            sub = inp[rs:re+1, cs:ce+1]
            vals = sub[sub > 0]
            if len(vals) > 0:
                colors, counts = np.unique(vals, return_counts=True)
                row.append(int(colors[np.argmax(counts)]))
            else: row.append(0)
        result.append(row)
    return result
```


## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
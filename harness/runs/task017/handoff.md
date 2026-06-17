# Handoff — task017

solved: False

## Synthesis
## Task 017 - Tile Pattern Fill (clear_colors)

### Rule (VERIFIED - all 266 examples pass check_rule)
The grid contains a repeating square tile pattern with some cells zeroed out. The task is to fill zeros based on the tile. The tile period P (row period = col period) ranges from 2-9 across all examples. Observed periods: {2,4,5,6,7,8,9}.

**Algorithm:** Find smallest valid P in {2..9}: for each phase (i,j) where i=r%P, j=c%P, all non-zero cells at that phase must agree. Build tile from non-zero cells, fill zeros.

### Current Solution
Cost 33807. Description: "Five parallel ReduceMax/Equal/And/ReduceSum chains score each candidate tile period; Where selects winner and Pad outputs it."

### Verified Rule (Python)
```python
def transform(grid):
    grid = np.array(grid, dtype=int)
    H, W = grid.shape
    for P in range(2, 11):
        valid = True
        for i in range(P):
            for j in range(P):
                vals = set()
                for r in range(i, H, P):
                    for c in range(j, W, P):
                        if grid[r, c] != 0:
                            vals.add(grid[r, c])
                if len(vals) > 1:
                    valid = False; break
            if not valid: break
        if valid:
            best_P = P; break
    tile = np.zeros((P, P), dtype=int)
    for i in range(P):
        for j in range(P):
            for r in range(i, H, P):
                for c in range(j, W, P):
                    if grid[r, c] != 0:
                        tile[i, j] = grid[r, c]; break
    out = grid.copy()
    for r in range(H):
        for c in range(W):
            if out[r, c] == 0:
                out[r, c] = tile[r % P, c % P]
    return out.tolist()
```

### Key Insight for ONNX: Dilated MaxPool
For a FIXED P, `MaxPool(input, kernel=K×K, dilation=P×P, stride=1, padding=pad)` on the one-hot input gives the correct one-hot output in a SINGLE op. This is because all cells at the same dilated positions have the same phase/color.

Parameters for 21×21 grid:
- P=2: kernel(11,11), dilation(2,2), pad(10,10)
- P=4: kernel(6,6), dilation(4,4), pad(10,10)  
- P=5: kernel(5,5), dilation(5,5), pad(10,10)
- P=6: kernel(4,4), dilation(6,6), pad(9,9)
- P=7: kernel(3,3), dilation(7,7), pad(7,7)
- P=8: kernel(3,3), dilation(8,8), pad(8,8)
- P=9: kernel(3,3), dilation(9,9), pad(9,9)

### What to try next
1. **Slice to 21×21 first** to reduce intermediate sizes (~17640 bytes vs 36000)
2. Compute 7 dilated MaxPool outputs (one per P)
3. For each, check consistency with non-zero input cells (ArgMax comparison × nonzero_mask → ReduceMin → scalar valid flag)
4. Chain Where operations: `Where(valid_2, mp_2, Where(valid_4, mp_4, Where(valid_5, mp_5, ...)))` to select first valid
5. Pad result to 30×30 as final output

**Cost estimate:** 7 MaxPool intermediates (7×17640=123480) + 6 Where intermediates (6×17640=105840) ≈ 229K bytes. This exceeds 33807, so the current solution must use a fundamentally different (cheaper) structure.

**Alternative cheap approach:** Instead of full-grid MaxPool outputs, compute only the P×P tile for each candidate (small tensor ~3240 bytes max), score via ReduceSum on non-zero matches, Where-chain to select tile, then Resize to 30×30 as final output. This keeps intermediates tiny until the final expansion.

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
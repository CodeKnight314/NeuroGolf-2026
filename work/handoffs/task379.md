# Handoff — task379

solved: False

## Synthesis
## Rule (VERIFIED CORRECT on all 266 examples via check_rule)

The grid has color-8 full rows OR full columns (never both), and color-2 dots scattered around.

**Rule:** Each color-2 dot extends a line of 2s perpendicular to the 8-lines, reaching the nearest full row/column(s). At each intersection where a 2-line meets an 8-line, a 3×3 block of 8s appears with center=2.

Concretely:
1. Detect full rows of 8 (`ReduceMin(ch8, axis=3) > 0.5`) or full columns (`ReduceMin(ch8, axis=2) > 0.5`)
2. For each dot at (dr,dc): if 8-lines are rows, draw vertical line of 2s from dot to nearest full row above/below. If 8-lines are columns, draw horizontal line to nearest full col left/right.
3. At each intersection (where line meets 8-line), place 3×3 halo: center=2, all 8 neighbors=8. Halos overwrite lines.
4. Everything else unchanged.

**Verified Python transform:**
```python
def transform(grid):
    grid = np.array(grid); h, w = grid.shape; out = grid.copy()
    ch8 = (grid == 8); ch2 = (grid == 2)
    full_rows = np.where(ch8.all(axis=1))[0]
    full_cols = np.where(ch8.all(axis=0))[0]
    dots = list(zip(np.where(ch2)[0], np.where(ch2)[1]))
    if len(full_rows) > 0 and len(full_cols) == 0:
        for dr, dc in dots:
            above = full_rows[full_rows < dr]
            if len(above) > 0:
                fr = above.max()
                out[min(dr,fr):max(dr,fr)+1, dc] = 2
                for rr in range(max(0,fr-1), min(h,fr+2)):
                    for cc in range(max(0,dc-1), min(w,dc+2)):
                        out[rr,cc] = 2 if (rr==fr and cc==dc) else 8
            below = full_rows[full_rows > dr]
            if len(below) > 0:
                fr = below.min()
                out[min(dr,fr):max(dr,fr)+1, dc] = 2
                for rr in range(max(0,fr-1), min(h,fr+2)):
                    for cc in range(max(0,dc-1), min(w,dc+2)):
                        out[rr,cc] = 2 if (rr==fr and cc==dc) else 8
    elif len(full_cols) > 0 and len(full_rows) == 0:
        for dr, dc in dots:
            left = full_cols[full_cols < dc]
            if len(left) > 0:
                fc = left.max()
                out[dr, min(dc,fc):max(dc,fc)+1] = 2
                for rr in range(max(0,dr-1), min(h,dr+2)):
                    for cc in range(max(0,fc-1), min(w,fc+2)):
                        out[rr,cc] = 2 if (rr==dr and cc==fc) else 8
            right = full_cols[full_cols > dc]
            if len(right) > 0:
                fc = right.min()
                out[dr, min(dc,fc):max(dc,fc)+1] = 2
                for rr in range(max(0,dr-1), min(h,dr+2)):
                    for cc in range(max(0,fc-1), min(w,fc+2)):
                        out[rr,cc] = 2 if (rr==dr and cc==fc) else 8
    return out.tolist()
```

## What I tried for ONNX graph
- Analyzed the "segment" approach: full rows/cols divide grid into segments; any dot in a segment fills the whole segment in that column/row.
- Considered iterative spread with CumSum (barrier-limited flood fill) but each approach needed many (1,1,30,30) intermediates (~36KB each), making cost high.
- Never got to building/compiling a spec — spent too long analyzing ONNX construction.

## Current cost to beat: 71699
Current trick: MaxPool + Conv + Where + ReduceSum + Greater cascade.

## Concrete next steps for next model
1. **Build the ONNX graph directly using onnx.helper** (not spec JSON) for maximum control. Use opset 14.
2. **Key construction strategy:** Handle two cases (full rows vs full columns) and combine with Where based on which exists.
3. **For the "spread" computation**, consider: (a) Use iterated MaxPool with barrier masking (MaxPool propagates dot mask, multiply by (1-row_full) to stop at barriers), unroll ~5 iterations since grid ≤30 rows. Or (b) Use CumSum to compute cumulative dot counts, then for each row find if dots exist since last barrier.
4. **Cheap halo:** Once you have line_mask and intersection_mask (= line_mask × row_full), dilate intersection with a 3×3 MaxPool or manual Pad/Slice to get halo.
5. **Build output channel-by-channel** using Concat with a shared zero initializer to avoid full (1,10,30,30) intermediates where possible.
6. **Use fp16 intermediates** to halve memory cost of each (1,1,30,30) tensor.
7. Test with compile_score, submit when ready:true and cost<71699.

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
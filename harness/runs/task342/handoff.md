# Handoff — task342

solved: False

## Synthesis
## Task 342 - Exact rule found, graph needs fixing and submission

### Rule (VERIFIED correct on all 266 examples via check_rule):
There is always a 2x2 block of color 8 and exactly 4 single cells (non-zero, non-8). Each single cell is placed at the nearest corner of the 2x2 block based on which quadrant it falls in relative to the block center (r0+0.5, c0+0.5):
- Upper-left quadrant (r ≤ r0, c ≤ c0) → TL corner (r0, c0)
- Upper-right quadrant (r ≤ r0, c > c0) → TR corner (r0, c0+1)  
- Lower-left quadrant (r > r0, c ≤ c0) → BL corner (r0+1, c0)
- Lower-right quadrant (r > r0, c > c0) → BR corner (r0+1, c0+1)

All grids are always 10×10.

### Python transform (verified):
```python
def transform(grid):
    grid = np.array(grid)
    block_r0 = block_c0 = None
    for r in range(9):
        for c in range(9):
            if grid[r,c]==8 and grid[r,c+1]==8 and grid[r+1,c]==8 and grid[r+1,c+1]==8:
                block_r0, block_c0 = r, c; break
        if block_r0 is not None: break
    center_r, center_c = block_r0+0.5, block_c0+0.5
    output = np.zeros_like(grid)
    corners = [(block_r0,block_c0),(block_r0,block_c0+1),(block_r0+1,block_c0),(block_r0+1,block_c0+1)]
    for r in range(10):
        for c in range(10):
            v = grid[r,c]
            if v != 0 and v != 8:
                if r < center_r and c < center_c: pos=corners[0]
                elif r < center_r and c >= center_c: pos=corners[1]
                elif r >= center_r and c < center_c: pos=corners[2]
                else: pos=corners[3]
                output[pos[0],pos[1]] = v
    return output.tolist()
```

### What I built:
A JSON spec (spec342.json) with ~133 nodes using: Slice to 10x10, Conv to detect block, ArgMax for position, ROW/COL grids via Mul broadcast, Less/Greater for quadrant masks, 1x1 Conv for weighted color map, ReduceSum per quadrant, position masks, color_map construction, one-hot via Less(Abs(color_map-c), 0.5), Concat, Pad to 30x30.

### What went wrong:
1. First compile_score attempt failed because the spec had no Input node
2. I fixed by adding input node but the output node and Pad node ordering got confused
3. The spec file got into a bad state with output before pad_out

### Immediate next steps:
1. Rebuild spec342.json cleanly with proper structure: input node first, all ops in correct dependency order, output node last referencing the Pad result
2. The Pad node should have `constant_value` attribute (not `value`) for opset 14
3. Run compile_score - if errors, use hint/diff to fix
4. Once ready:true, submit immediately

### Current cost target:
Current best is 11613. The approach is valid but bloated (~133 nodes, many intermediates). Could potentially optimize later but FIRST priority is getting a correct compile_score.


## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Graph must have exactly one Input node (found 0).
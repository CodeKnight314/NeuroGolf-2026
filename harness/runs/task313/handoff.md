# Handoff — task313

solved: False

## Synthesis
<tool_call>
<function=write_handparameter name="summary">## Task 313 — Checkerboard Pattern Extension (unsolved in optimize mode)

### Verified Rule (266/266 all examples pass)
```python
def transform(grid):
    g = np.array(grid)
    bg = int(g[-1, -1])  # background = bottom-right corner color
    pattern_colors = []
    for v in g[0]:
        v = int(v)
        if v != bg and v not in pattern_colors:
            pattern_colors.append(v)
    period = len(pattern_colors)  # always 2 or 3
    H, W = g.shape
    out = np.zeros_like(g)
    for r in range(H):
        for c in range(W):
            idx = (r % 2 + c + 1) % period
            out[r, c] = pattern_colors[idx]
    return out.tolist()
```

**Rule:** Extract ordered distinct non-background colors from row 0 (period 2 or 3). Output at (r,c) = pattern_colors[(r%2 + c + 1) % period]. Background color is the bottom-right corner value.

### Current Solution (cost 62782, correct)
Uses: Slice to extract checkerboard tile, Mul chains for (i+j)%2 parity masks, Where to select between two checkerboard colors. Details not fully known but dossier says: `[Slice,Mul,Add,Where,ReduceMax]`.

### What I Tried (all correct but too expensive)
1. **Gather-based approach**: Extract pattern_colors[0..2] from input row 0 via Slice, build slot maps for period 2 and period 3, use Where to select slot based on period detection (dot product of pat0*pat2 > 0.5), flatten slot_map to INT64 indices, Gather from (10,3) pat_vec, Reshape to (1,10,30,30), mask with grid occupancy.
   - **Cost 96742** (1837 params + 94905 memory). Correct on all 266 examples.
   - **golf_search** with fp16 brought it to 89340, still > 62782.
   - Main cost: many (1,1,30,30) intermediates (slot maps, coord grids, parity computations) + (1,10,30,30) output Gather result.

2. **Precomputed slot maps**: Stored slot_p2[r][c] = (r+c+1)%2 and slot_p3[r][c] = (r%2+c+1)%3 as 900-float constants to eliminate coord arithmetic ops. Saved ~80KB but still 96742.

### Key Cost Analysis
The bottleneck is the (1,10,30,30) Gather output (36KB) + the grid mask + all the slot computation intermediates. The existing 62782 solution somehow avoids this overhead.

### Concrete Next Steps for Next Model
1. **Study the existing 62782 solution directly**: The dossier says it uses `[Slice,Mul,Add,Where,ReduceMax]`. It likely works in a small tile region (the checkerboard pattern has period 2 or 3) and uses Conv or direct construction rather than Gather. Try to reverse-engineer it or build a similar approach.
2. **Alternative cheap approach**: Since the pattern is highly regular, use a 1x1 depthwise Conv or ConvTranspose that directly constructs the checkerboard. The pattern repeats with period 2 (for 2 colors) or period 3 (for 3 colors) — a small convolution kernel could tile it.
3. **Separable approach**: The output factors as: color_selection depends on slot_map, which depends on (r%2+c+1)%period. Build slot_map more cheaply and use a tiny lookup.
4. **Consider that the output grid may be much smaller than 30x30** — the output is same-size as input grid, not necessarily full 30x30. But the grader pads to 30x30 internally.
5. The task class says `size_relation: same_size, palette_behavior: colors_removed, transform_guess: clear_colors` — it's categorized as a "clear colors" task.</parameter>
</function>
</tool_call>

## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 175945, "points": 12.922073274818011, "params": 1840, "memory": 174105, "arc_agi": {"right": 4, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 62782, "cheaper": false, "note": "correct but NOT cheaper than the current 62782 (yours 175945). In optimize mode a solution is only accepted if cost < 62782. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node 'sp2' uses unknown op 'Mod'.
- 2. compile_score: ready=True cost=175945 err=None
- 3. compile_score: ready=True cost=96742 err=None
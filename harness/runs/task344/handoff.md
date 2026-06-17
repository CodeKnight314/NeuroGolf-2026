# Handoff — task344

solved: False

## Synthesis
## Task 344 — Recolor 3+2 adjacency pairs to 8

### Rule (VERIFIED via check_rule: 266/266 correct)
For each cell in the grid:
- If color 3 has a 4-connected neighbor of color 2 → change to color 8
- If color 2 has a 4-connected neighbor of color 3 → change to color 0
- All other cells keep their original color

### Approach: Single Conv (3x3, pad=1, 10ch in/out, 910 params)
Weight W[10,10,3,3] + bias[10] implements the rule as a per-cell classification:
- Channel 0 (background): center=0→2, center=2→-0.5, center=3→-10; adj3 neighbors→+1; bias=0
- Channels 1,4,5,6,7,9 (identity): center=2, others=-10; bias=-1  
- Channel 2 (keep 2): center=2, adj3→-1; bias=-1
- Channel 3 (keep 3): center=3, adj2→-1; bias=-1
- Channel 8 (3→8): center=3→2, center=8→3, adj2→+1; bias=-2

### What failed and WHY
The Conv produces correct values inside the grid but at positions JUST OUTSIDE the grid boundary (e.g., row 7 for a 7-row grid), the kernel overlaps with grid cells, and the output is all-channels ≤ 0 → decoded as value 10 (no color). This causes a **grid size mismatch**: the grader decodes the one-hot to an integer grid, and value-10 cells at the boundary extend the grid (e.g., 8x9 instead of 7x9).

Two attempted fixes, both failed:
1. **b[0]=0.1** (positive bias): Makes channel 0 > 0 everywhere, so outside-grid cells decode as 0. BUT the grader compares raw (1,10,30,30) one-hot tensors, and the expected output has ALL channels = 0 outside the grid. My output has channel 0 = 1 there → mismatch. Result: 0/4 arc_agi, 0/262 arc_gen.
2. **b[0]=0** (zero bias): Outside-grid cells have all channels ≤ 0 → thresholded all-0 → matches expected tensor. BUT the grader ALSO decodes to integer grid and reports size mismatch (value 10 at boundary cells). Result: 2/4 arc_agi, 120/262 arc_gen.

### Key insight about the grader
The grader appears to compare **decoded integer grids** (not raw tensors). It decodes the one-hot, strips trailing empty cells, then compares. Value 10 (no active channel) is treated as non-empty, preventing proper stripping. This means: **cells outside the grid MUST have channel 0 > 0** (to decode as value 0 = background, which gets stripped), while **cells inside the grid with non-zero values MUST have channel 0 ≤ 0**.

### Closest partial
b[0]=0 version: 122/266 correct (46%). Content is 100% correct inside the grid. Only fails on boundary size issue.

### Concrete next steps
1. **Multi-op approach**: Compute grid occupancy mask (sum of all input channels via 1x1 Conv or ReduceMax), then multiply with main Conv output to zero out outside-grid cells. Cost: ~910 + 3600 bytes intermediate.
2. **Separate boundary handling**: After main Conv (b[0]=0), add a small Conv that detects "empty center" (all inputs = 0) and boosts channel 0. The center position (1,1) of the kernel sees the cell itself. For outside-grid cells, all inputs at center = 0, so a weight like W_boost * (1 - sum_of_center_inputs) could work—but this is nonlinear and can't be done with a single Conv.
3. **Two Convs**: Conv1 computes transformation (b[0]=0), Conv2 computes grid mask (1x1, all weights=1, bias=0, output=sum per cell). Then Mul(Conv1, mask). This adds ~10 params + 1 intermediate tensor.
4. **Try b[0]=0 with onnx.helper build** (avoid spec compiler): Build ModelProto directly with opset 14, evaluate via lab.scorer to debug exact ONNX output vs simulation.

## Best partial seen
- arc-gen/agi pass fraction: 0.4586
- best score: {"ready": false, "cost": 910, "points": 18.186555400489105, "params": 910, "memory": 0, "arc_agi": {"right": 2, "wrong": 2}, "arc_gen": {"right": 120, "wrong": 142}, "error": null, "target_cost": 910, "cheaper": false, "fail_example": {"input": [[0, 0, 0, 0, 2, 0, 0, 0, 5], [0, 2, 0, 0, 0, 0, 3, 2, 0], [0, 3, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 5, 0, 0, 0, 2], [5, 0, 0, 2, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 3, 0], [5, 3, 0, 0, 0, 5, 0, 2, 0]], "expected": [[0, 0, 0, 0, 2, 0, 0, 0, 5], [0, 0, 0, 0, 0, 0, 8, 0, 0], [0, 8, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 5, 0, 0, 0, 2], [5, 0, 0, 2, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 8, 0], [5, 3, 0, 0, 0, 5, 0, 0, 0]], "predicted": [[0, 0, 0, 0, 2, 0, 0, 0, 5], [0, 0, 0, 0, 0, 0, 8, 0, 0], [0, 8, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 5, 0, 0, 0, 2], [5, 0, 0, 2, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 8, 0], [5, 3, 0, 0, 0, 5, 0, 0, 0], [10, 0]]}, "diff": "size mismatch: expected 7x9, got 8x9"}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=910 err=None
- 2. compile_score: ready=False cost=910 err=None
- 3. compile_score: ready=False cost=910 err=None
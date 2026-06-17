# Handoff — task256

solved: False

## Synthesis
<tool_call>
<function=write_handparameter=summary>
## Task 256 — Handoff

### Rule (VERIFIED: check_rule 266/266 all_match)
Find the horizontal bar of color 2 (contiguous 2s from column 0 in some row). Let `bar_row` = row index, `bar_length` = number of 2s. Compute `S = bar_length + bar_row`. For each cell (r,c):
- Color 3 (above triangle): r < bar_row AND r+c < S
- Color 2 (bar): r == bar_row AND c < bar_length  
- Color 1 (below triangle): r > bar_row AND r+c < S
- Color 0 (background): cell is within the grid (any input channel > 0) AND not in the triangle

### What I built
ONNX graph (spec256.json) that implements this rule. **It is EXACTLY correct** (ready:true, 4/4 arc_agi + 262/262 arc_gen). 

### Cost issue
Current cost: **33184** (target: **18081**). The existing solution costs 18081 using [ReduceSum, Sub, Relu, Min, Mul] — a different construction.

### Cost breakdown of my solution
- params: 944 (mostly zero_ch 900-element constant)
- memory: 32240 (too many 10×30×30 intermediates: bg_f, mask1_f, ch2_f, mask3_f + grid_sum, triangle, not_tri, bg_mask = many full-grid tensors)

### Key insights for cost reduction
1. **Background is the expensive part** — computing grid occupancy (ReduceSum over input channels) adds a full (1,10,30,30) → (1,1,30,30) intermediate. Consider: background = NOT any triangle mask cell, but ONLY within the grid. The grid boundary could be derived from just channel 0 of the input (Slice ch0 = grid background).
2. **Current solution trick** (from dossier): "ReduceSum locates bar row and length; Sub/Relu/Min computes Manhattan-distance triangles above (3) and below (1); Mul masks each triangle; Sum composites." — This suggests computing the triangle as a distance formula: cells within Manhattan distance = bar_length from the bar row, on the correct side. This avoids the `RC < S` diagonal and uses simpler arithmetic.
3. **The current solution likely outputs the (1,10,30,30) output directly** with only ~18081 cost, meaning it uses fewer intermediates — possibly computing both color masks and background in a more fused way, or using a single expression that naturally produces 0 for grid background (channel 0 included in the output).
4. **Float16 could halve intermediate memory** if needed.
5. **The zero_ch constant is 900 params** — could be replaced by a single 0.0 scalar constant referenced multiple times if the spec compiler supports that.

### Concrete next steps
1. Reverse-engineer the 18081-cost solution if its build script is accessible (check similar_solutions for task256 or run cost_breakdown on the existing spec)
2. Try the Manhattan-distance approach: for above-bar cells, color 3 where (bar_row - r) + c < bar_length, i.e., c < bar_length - (bar_row - r) = bar_length - dist; for below-bar, color 1 where (r - bar_row) + c < bar_length
3. Minimize intermediates: compute the full triangle in ONE expression, use a single Cast for the output
4. Consider: bg = grid_occ AND NOT triangle, where grid_occ = input channel 0 (background within grid) — this is FREE (already in input, just slice channel 0)
</parameter>
</function>
</tool_call>

## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 33184, "points": 14.590176888970745, "params": 944, "memory": 32240, "arc_agi": {"right": 4, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 18081, "cheaper": false, "note": "correct but NOT cheaper than the current 18081 (yours 33184). In optimize mode a solution is only accepted if cost < 18081. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=None cost=None err=tool compile_score raised: 'utf-8' codec can't decode byte 0xfc in position 3: invalid start byte
- 2. compile_score: ready=False cost=23283 err=None
- 3. compile_score: ready=True cost=33184 err=None
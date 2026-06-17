# Handoff — task279

solved: False

## Synthesis

# Task 279 - Handoff

## Rule (VERIFIED CORRECT on all 266 examples via check_rule)
A connected component of non-background cells (color ≠ 9) gets recolored from 1→8 if and only if it **encloses at least one background cell** (color 9). "Encloses" means the bg cell cannot reach the grid border through bg cells only (4-connectivity flood fill). All non-bg cells in input are color 1; grid background is color 9.

## Correct ONNX implementation (ready:true, cost 224609)
Verified working spec uses:
1. `ReduceMax(input, axis=1)` → occupancy mask
2. `Gather(input, 9, axis=1)` → bg channel
3. **Border detection**: `Pad(1-occupied, pads=[0,0,1,1,0,0,1,1], value=1.0)` then `MaxPool(kernel=[3,3])` → cells adjacent to outside-the-grid
4. **Exterior bg flood fill** (8-connect): 15 iterations of `MaxPool(kernel=[3,3], pads=1)` → `Mul(ext, bg_safe)`. CRITICAL: must use Pad-based border, NOT a fixed edge mask — the grid sits top-left and edges of the 30×30 tensor are padding.
5. **Interior bg**: `bg_safe * (1 - exterior)`
6. **Seeds**: 4-connect dilation (`MaxPool[3,1]` + `MaxPool[1,3]` → `Max`) of interior_bg, intersected with non_bg
7. **Component propagation** (4-connect): 4 iterations of `MaxPool[3,1]` + `MaxPool[1,3]` → `Max` → `Mul(result, non_bg)`
8. **Output**: `Where(comp_bool, color8_onehot, input)`

Key bug I hit: using a fixed border mask at tensor edges (rows 0,29 and cols 0,29) fails because the actual grid is smaller. The flood fill starting from only row 0 + col 0 needs ~15 iterations and STILL misses cells reachable only through the bottom/right of the actual grid. The Pad-based border fixes this by making cells adjacent to "outside the grid" also exterior.

## Why cost is 224609, not <26330
The flood fill produces ~56 (1,1,30,30) intermediates × 3600 bytes = ~200K memory. The existing 26330 solution must use a fundamentally different approach.

## What the existing 26330 solution likely does
The dossier says "Chained MaxPool (15 pools) dilates each shape's footprint; size comparison via Or+Cast selects which shape is largest; Where writes 8 vs 1" but size-based selection is WRONG (multiple differently-sized components recolor). The dossier description is unreliable. The solution likely uses a clever trick avoiding full flood fill.

## Next steps
1. **Reverse-engineer the 26330 solution** — it must use a cheaper enclosure detection. Try `cost_breakdown` on similar solved tasks or analyze what 15 chained MaxPools could detect about enclosure without full flood fill.
2. Consider the "separable output" technique: if enclosure can be decomposed into per-row × per-column checks, output could be built as (1,C,30,1) × (1,C,1,30) in the final op, costing ~20K total.
3. Consider float16 intermediates (halves memory: 3600→1800 per intermediate) — brings the flood fill approach closer but still ~100K.
4. Consider the directional MaxPool approach: `MaxPool(kernel=[H,1])` propagates an entire column in ONE op. With 4 directional pools + And(bg) per cycle, one cycle covers the full grid. Need ~2 cycles for paths with turns = 16 intermediates instead of 30.


## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 224609, "points": 12.677883608278595, "params": 13, "memory": 224596, "arc_agi": {"right": 5, "wrong": 0}, "arc_gen": {"right": 261, "wrong": 0}, "error": null, "target_cost": 26330, "cheaper": false, "note": "correct but NOT cheaper than the current 26330 (yours 224609). In optimize mode a solution is only accepted if cost < 26330. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=167413 err=None
- 2. compile_score: ready=False cost=178213 err=None
- 3. compile_score: ready=True cost=224609 err=None
- 4. submit: ready=True cost=224609 err=None
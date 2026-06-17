# Handoff — task278

solved: False

## Synthesis
## Task 278 - OPTIMIZE MODE (current cost 21640, need < 21640)

### Rule (VERIFIED - all 265 examples pass check_rule):
Find red (color 2) cells with ≥1 red 4-connected neighbor ("cluster centers"). Dilate these cluster centers by Chebyshev distance 1 (3x3 MaxPool). Non-red cells in the dilated region become green (color 3). Must stay within grid boundaries (cells outside the one-hot grid are all-zero).

### My correct graph (cost 22536 - too expensive):
- Slice ch2 → is_red (float 3600B)
- Conv(3x3 cross kernel, pads=1) → count of 4-connected red neighbors (float 3600B)
- Mul(is_red, count) → weighted cluster mask (float 3600B)
- MaxPool(3x3, pads=1) → dilated (float 3600B)
- ReduceMax(input, axes=1) → in_grid mask (float 3600B) [needed because MaxPool bleeds 1px beyond grid]
- 5 bool intermediates: Greater(dilated), Less(is_red), Greater(in_grid), 2x And → (5×900=4500B)
- Where(green_mask, green_template, input) → output

Total: 36 params + 22500 memory = 22536

### Why it's 896B over budget:
5 float intermediates × 3600B + 5 bool intermediates × 900B = 22500. Need ≤21604 memory.

### Approaches tried:
1. **Padded Conv(pads=0) instead of MaxPool(pads=1)** to avoid in_grid: Shifts the spatial alignment; edges get wrong values. Not equivalent.
2. **Center+cross kernel (includes self)** to skip Mul: False positives for non-red cells with ≥2 red neighbors.
3. **Float arithmetic (dilated*(1-is_red)*in_grid)** to merge bools: 3 extra float intermediates cost 10800B vs 4500B for bools. Much worse.
4. **golf_search**: Found no improvements.
5. **fp16 intermediates**: Cast input to fp16 adds 18000B overhead. Net worse.

### Key constraint:
The in_grid mask is essential because MaxPool(pads=1) bleeds cluster centers 1 pixel beyond the grid boundary. Without it, the output grid is wider/taller than expected.

### Concrete next steps for another model:
1. **Try the "Separable output" pattern**: Since green_mask = f(row,col) factors through row and column projections, try building per-row and per-column masks separately and combining in the final op. A (1,1,30,1) row mask × (1,1,1,30) col mask broadcasts to (1,1,30,30) as the final output — zero intermediate memory.
2. **Try eliminating in_grid by using Pad+MaxPool(pads=0)**: Pad weighted to (1,1,32,32) with zeros, then MaxPool(pads=0) gives (1,1,30,30). The zero-padding absorbs the boundary bleed. Cost: one Pad intermediate (3600B) but eliminates ReduceMax+Greater+And (3600+900+900=5400B). Net savings: ~1800B.
3. **Try combining not_red and in_grid into one op**: Since in_grid=1 inside grid and is_red is 0/1, compute `not_red_in_grid = Greater(in_grid - is_red, 0.5)` — saves one And (900B) but adds one Sub (3600B). Net worse unless Sub can be avoided.
4. **Try fp16 only for the bool intermediates**: Cast bool→fp16 before And operations. Bools are already 1 byte, so fp16 doesn't help here.
5. **Consider entirely different rule interpretation** — the 21640 solution uses 3 Convs which might detect cluster density at different scales, avoiding the Mul and ReduceMax entirely.

## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 22536, "points": 14.977130690443792, "params": 36, "memory": 22500, "arc_agi": {"right": 3, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 21640, "cheaper": false, "note": "correct but NOT cheaper than the current 21640 (yours 22536). In optimize mode a solution is only accepted if cost < 21640. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Output node must have exactly one input.
- 2. compile_score: ready=False cost=17136 err=None
- 3. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, ("safe_name_12", ReduceMax, "", -1) : ("input": tensor(float),"safe_name_5": tensor(int64),) -> ("safe_name_12",) , Error Node(safe_name_12) with schema(::ReduceMax:1) has input size 2 not in range [min=1, max=1].
- 4. compile_score: ready=True cost=22536 err=None
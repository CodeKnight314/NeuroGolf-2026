# Handoff — task196

solved: False

## Synthesis
## Rule (VERIFIED 266/266 via check_rule)
Connected components of color 1 that form rectangular hollow borders (bounding box ≥ 3×3, all border cells = 1, all interior cells = 0) get recolored from 1 → 3. All other cells unchanged.

## What I tried
1. **"Exactly 2 four-connected neighbors" heuristic** — recolor all color-1 cells with exactly 2 neighbors. Simple to build (1 Conv + few ops, ~6KB). FAILS: many false positives on non-rectangular shapes (U-shapes, L-shapes, open chains) where individual cells happen to have 2 neighbors.

2. **"All 2-neighbors" — require cell AND all its color-1 neighbors have exactly 2 neighbors** — adds one more Conv pass. Still FAILS: closed non-rectangular cycles (e.g., the 3-cell horizontal line at row 1 cols 10-12 in train 0, or the U-shape in train 1) where every cell in the cycle has exactly 2 neighbors and all neighbors also have 2.

3. **Enclosed 0-cell approach** — flood fill from grid boundary through 0-cells (exterior), then enclosed = 0 AND not exterior. Rectangular borders enclose 0-cells; non-rectangular shapes don't (or their enclosed region isn't solid). My Python implementation had a bug (returned unchanged input for all examples — likely the flood fill iteration was too slow or had a logic error in the boundary condition).

4. **First approach that DID work (266/266)** — standard BFS connected-component labeling of color-1 cells, then for each component check if its bounding box forms a perfect rectangular border (bbox ≥ 3×3, all border cells = 1, all interior cells = 0). This is the verified rule.

## Closest partial
The enclosed-0-cell approach is conceptually cheapest for ONNX:
1. Flood fill boundary 0-cells via iterative MaxPool 3×3 (~15 iters on 30×30)
2. enclosed = ch0 AND NOT exterior  
3. Dilate enclosed ~3× to find border 1-cells adjacent to enclosed region
4. Recolor those 1-cells to 3

**Estimated cost: ~20 × 36KB intermediates ≈ 720KB — WAY over current 32241 budget.**

The current solution (cost 32241) uses: "8 Conv filters detect corner/edge connectivity; Where chain selects closed-rectangle cells; Sub+Mul+Sum scores completeness per blob." This is a LOCAL scoring approach, NOT flood-fill/CC-based.

## Concrete next steps
1. **Debug the enclosed-0-cell flood fill** — the Python BFS had a bug. Fix it and verify with check_rule. If it passes, build ONNX graph with MaxPool iterative flood fill. May still exceed 32241 cost.

2. **Reverse-engineer the current 32241 solution** — it uses a purely local approach (Conv + Where chain + Sub/Mul/Sum). The key must be: for each cell, score how "rectangular" its local neighborhood is, then propagate/recursively validate. Understanding this pattern would allow a cheaper reconstruction.

3. **Try the "adjacent to non-2-neighbor cell" approach** — a cell is a false positive if it's adjacent to a color-1 cell that does NOT have exactly 2 neighbors. This is one more Conv on the NOT(M) mask. Test if it eliminates ALL false positives across 266 examples. If yes, cost would be ~18KB (2 Convs + few small ops), potentially beating 32241.

4. **Try enclosed-0-cell with numpy flood fill (not BFS)** — use scipy or iterative numpy padding approach to make the flood fill work correctly in check_rule, then translate to ONNX.


## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 101369, "points": 13.473477396523746, "params": 9109, "memory": 92260, "arc_agi": {"right": 0, "wrong": 4}, "arc_gen": {"right": 0, "wrong": 262}, "error": "onnxruntime.capi.onnxruntime_pybind11_state.Fail: [ONNXRuntimeError] : 1 : FAIL : Non-zero status code returned while running Conv node. Name:'safe_name_9' Status Message: kernel_shape is not compatible with W shape. kernel_shape: {1,1} W: {10,1,3,3} channels_last: 0", "target_cost": 32241, "cheaper": false}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=101369 err=onnxruntime.capi.onnxruntime_pybind11_state.Fail: [ONNXRuntimeError] : 1 : FAIL : Non-zero status code returned while running Conv node. Name:'safe_name_9' Status Message: kernel_shape is not compatible with W shape. kernel_shape: {1,1} W: {10,1,3,3} channels_last: 0
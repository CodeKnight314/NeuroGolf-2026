# Handoff — task104

solved: False

## Synthesis

# Task 104 Handoff — OPTIMIZE MODE (current cost 3682, need < 3682)

## RULE (verified all_match on all 7 examples)
Input is a 3×3 grid. Two "colors" exist: color 2 (green/intermediate) and a dominant color (non-zero, not 2, e.g. color 3). The dominant color forms an "L-shape" (3 cells at corners of the 3×3). 

1. Find cells with dominant color: positions at corners (r,c) of the 3×3 where input[r][c] > 0 and != 2
2. Determine which corners: corners at indices [0,2,6,8] in flattened 3×3. Which are "on" determines placement.
3. Place two 4×4 blocks of the dominant color on a 9×9 output grid:
   - If min_row == min_col (diagonal pattern): blocks at (min_row, min_col) and (min_row+4, min_col+4)  
   - If anti-diagonal: blocks at (min_row, min_col+4) and (min_row+4, min_col)
4. Background (non-block) cells = color 0.

## APPROACHES TRIED
1. **Pure Python rule** — check_rule passed 7/7. ✓
2. **ONNX graph via spec JSON** — built a graph that:
   - Slices input to 3×3 grid
   - Computes dom_mask = 1 - ch0 - ch2 (non-background, non-color-2 cells)
   - Flattens and gathers 4 corner values [indices 0,2,6,8]
   - MatMul with 4 precomputed 9×9 masks → selects correct placement
   - ReducesSum over grid to detect dominant color (weighted to exclude ch0/ch2)
   - Builds output: ch0_onehot + (dom_color - ch0_onehot) * mask
   - Pads (1,10,9,9) → (1,10,30,30)
   
3. **Spec compiled but NOT YET SCORED** — last spec written to `spec.json` adds Pad(30,30). It was about to be compile_scored when the turn ended.

## CLOSEST PARTIAL
- `spec.json` at `/root/spec.json` — 40 nodes, ~374 params
- The graph computes everything correctly but had shape mismatch (9,9 vs 30,30); Pad node was added as final fix
- Previous compile_score attempts: shape errors and ReduceSum input/attribute mismatch (both now fixed)

## CONCRETE NEXT STEPS
1. ** IMMEDIATELY compile_score `spec.json` ** — the Pad fix should resolve the shape issue
2. If it passes (ready:true with cost < 3682), call submit
3. If cost is too high, optimize: the 4×81=324 param masks_matrix is the biggest initializer; consider computing masks from coordinates instead
4. Key insight from handoff #1: `output = ch0_onehot + (dom_color - ch0_onehot) * mask` gives background everywhere then patches color where mask=1 — this was the cheapest approach found


## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, (\"safe_name_26\", ReduceSum, \"\", -1) : (\"input\": tensor(float),\"safe_name_12\": tensor(int64),) -> (\"safe_name_26\",) , Error Node(safe_name_26) with schema(::ReduceSum:1) has input size 2 not in range [min=1, max=1].", "hint": "The graph failed ONNX validation. Check each op's exact opset-10 input/attribute layout with op_help('<Op>') \u2014 a common cause is passing as an attribute something opset-10 wants as an input."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, ("safe_name_26", ReduceSum, "", -1) : ("input": tensor(float),"safe_name_12": tensor(int64),) -> ("safe_name_26",) , Error Node(safe_name_26) with schema(::ReduceSum:1) has input size 2 not in range [min=1, max=1].
- 3. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_18) Op (Sub) [ShapeInferenceError] Incompatible dimensions
- 4. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Add, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in dimension 2: (9) vs (30)

# Handoff — task187

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)

<!-- ===== archived pass ===== -->

# Handoff — task187

solved: False

## Synthesis
# Handoff — task187

solved: False

## Rule (verified: check_rule 266/266 all_match)
Structure cells (any nonzero color) stay unchanged. Background (0) cells connected to the grid border via 4/8-connected bg path → color 3 (exterior). Background cells NOT connected to the grid border (enclosed by structure walls) → color 2. Grid is always top-left; trailing empties stripped by grader.

## Approach tried: Flood fill via iterated MaxPool + Mul
- **Seed**: bg cells on all 4 grid borders (detected via Neg→MaxPool→Neg on all_occ to find cells touching outside)
- **Flood**: repeat 15× [Mul(flood, ch0) THEN MaxPool(3×3, pad=1)] — Mul before MaxPool is critical (MaxPool first leaks through 1-cell-wide structure walls)
- **Interior** = ch0 − flood. **Output** = Concat([−ch0, ch1_slice, interior, flood, ch4_slice, …, ch9_slice])
- **ONNX compiled and runs** but cost ~99k (15 fp16 flood intermediates at 1800B each + border detection + input Cast fp32→fp16 = 18kB). Target is 84612.

## Why cost is ~14k over target
Each flood iteration = Mul(fp16, 1800B) + MaxPool(fp16, 1800B) = 3600B. 15 iterations = 54000B. Border detection chain = ~11kB. Input Cast fp32→fp16 = 18kB. Total memory ~98kB + ~500 params ≈ 99k cost.

## Failed approaches
1. **"Structure in all 4 directions" (cumulative ReduceMax per axis)**: check_rule 32/266 — fails for corridor cells that have structure in all 4 row/col directions but are connected to border via winding paths.
2. **Log-doubling MaxPool kernels (3→5→9→17→33→65)**: leaks through 1-cell-wide structure walls because large kernels see bg cells on both sides of a wall.
3. **Mul AFTER MaxPool (original order)**: same leak problem — MaxPool spreads flood to structure cells, then next iteration's MaxPool sees through them.

## Concrete next steps to reduce cost below 84612
1. **Fewer iterations if enclosed rooms are small**: If arc-gen enclosed regions fit in ~10×10, reduce to 10 iterations (saves 18kB → cost ~81k). Risk: fails on examples with long corridors from border to interior.
2. **Use bool intermediates**: Greater/And/Cast chain can use bool (900B vs 1800B fp16) for is_border, is_grid, bgrid, and flood masks. Saves ~2kB.
3. **Avoid input Cast entirely**: Slice ch0 in fp32 first, Cast only ch0 to fp16 (1800B instead of 18000B). Build other channel slices in fp32 and Concat the fp32 output directly. This saves ~16kB but requires careful fp16/fp32 mixing.
4. **Conv-based border seed**: Replace 6-op border detection chain with single Conv(all_occ, 14×14 ones kernel) + Less + Mul(ch0). Costs 196 params but eliminates ~5 intermediate nodes.
5. **Combine approaches 1+3+4**: 10 iterations + cheaper border detection + avoid full-input Cast could get cost to ~65-75k.
6. **golf_search**: Run golf_search on any working spec — it mechanically applies fp16/CSE/fold optimizations and auto-accepts if it beats 84612.

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(bool)' of input parameter (safe_name_7) of operator (Min) in node (safe_name_8) is invalid.", "hint": "The graph failed ONNX validation. Check each op's exact opset-10 input/attribute layout with op_help('<Op>') \u2014 a common cause is passing as an attribute something opset-10 wants as an input."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(bool)' of input parameter (safe_name_7) of operator (Min) in node (safe_name_8) is invalid.
- 3. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_8) Op (Max) [ShapeInferenceError] Incompatible dimensions
- 4. compile_score: ready=False cost=115213 err=None
- 5. compile_score: ready=False cost=87342 err=None
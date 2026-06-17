# Handoff — task173

solved: False

## Synthesis
(none provided)

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, (\"safe_name_33\", Pad, \"\", -1) : (\"input\": tensor(float),\"safe_name_7\": tensor(int64),) -> (\"safe_name_33\",) , Error Node(safe_name_33) with schema(::Pad:2) has input size 2 not in range [min=1, max=1].", "hint": "The graph failed ONNX validation. Check each op's exact opset-10 input/attribute layout with op_help('<Op>') \u2014 a common cause is passing as an attribute something opset-10 wants as an input."}

## Attempt trail (verifier results)
- 1. compile_score: ready=None cost=None err=tool compile_score raised: Expecting value: line 1 column 8673 (char 8672)
- 2. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, ("safe_name_33", Pad, "", -1) : ("input": tensor(float),"safe_name_7": tensor(int64),) -> ("safe_name_33",) , Error Node(safe_name_33) with schema(::Pad:2) has input size 2 not in range [min=1, max=1].

<!-- ===== archived pass ===== -->

# Handoff — task173

solved: False

## Synthesis
# Handoff — task173

## Rule (VERIFIED 266/266 via check_rule)
Template-based transform with 4 axes (H, V, D1, D2):
1. DETECT templates: for each cell with center color c, check if opposite neighbors on each axis agree on border color b (b≠c). Record template (axis, c, b).
2. COMPLETE: for each template (axis, c, b), fill empty cells where both axis-neighbors=b with color c.
3. STAMP: for each template (axis, c, b), set empty axis-neighbors of cells with value c to color b.

Confirmed on all 266 train+test+arc-gen examples.

## Feasibility
NOT infeasible — no connected components, no data-dependent conv kernels, no per-object matching needed. The transform is expressible via: Conv (pair detection) + MatMul (data-dependent template routing) + Gather/shift (stamping directions).

## Approaches tried
1. **Single Conv with fixed weights** (all 90 possible center-border pairs pre-encoded): FAILS because (a) threshold conflict — completion needs threshold=1.5α but stamping needs threshold<α, can't have both; (b) false positives when multiple pairs exist at same position with different center mappings; (c) center penalty suppresses both completion and stamping at non-empty positions.

2. **Conv+MatMul pipeline**: Conv detects pair sums (40ch, 3×3), MatMul computes template matrix T(10,40), MatMul applies T for completion/stamping. WORKS in numpy but too many intermediates: pair detection (72KB fp16) + 8 shifted inputs (144KB) + MatMul outputs (36KB) = 252KB+ minimum. Target is ~78KB total cost.

3. **2-layer Conv+Relu+Conv**: Limited to 5×5 receptive field, can't capture global template mapping. Not viable.

## Key bottleneck
The data-dependent template routing REQUIRES MatMul with a computed matrix T, and stamping requires 8 shifted copies of the input (one per neighbor direction). Each (1,10,30,30) fp16 intermediate = 18KB, and the pipeline needs 5-8 of them.

## Current solution
Cost 78195, uses [Conv, QLinearMatMul×15, Where, Transpose, Reshape]. QLinearMatMul uses int8 (1 byte/elem vs 4 for fp32), enabling 15 MatMuls within budget. Since QLinearMatMul is unavailable in the spec-compiler path, the equivalent must use regular MatMul on float32/float16.

## Concrete next steps
1. **Build with onnx.helper directly** (not spec JSON) using opset 14, fp16 intermediates to halve memory. Key pipeline: Cast→fp16, Conv(10→10,3×3) for H pair sums, Relu, MatMul for T, MatMul for completion, Gather×8 for shifts, MatMul for stamping, Max to combine, Cast→fp32 output. Target: 5-6 fp16 intermediates.
2. **Optimize shifts**: Combine 8 Gather ops into a single Conv(10→80, 3×3) that produces all 8 directional shifts in one intermediate (80ch fp16 = 144KB but only ONE intermediate instead of 8).
3. **Explore reducing axes**: Check if some arc-gen examples only use H/V axes (no diagonals), which would halve the shift requirements.
4. **Consider 2-stage MatMul**: Compute complete+stamp as T @ stacked_inputs where stacked_inputs concatenates pair_colors and shifted_inputs, reducing to 1-2 large MatMuls instead of many small ones.
5. **If cost ceiling hit**: The absolute floor is ~1 data-dependent (1,10,30,30) intermediate = 36KB fp32 or 18KB fp16 + Cast. With params, minimum achievable cost ≈ 20-40KB. Current 78195 is already near this floor with int8; with fp32/fp16 the floor is higher (~50-70KB achievable with careful design).

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
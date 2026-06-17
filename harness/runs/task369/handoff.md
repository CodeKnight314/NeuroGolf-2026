# Handoff — task369

solved: False

## Synthesis
## Task 369 — Recolor zeros by 4-connected component size

### Rule (VERIFIED correct on all 265 examples via check_rule)
- Input grid has colors 0 and 5 only
- Find 4-connected components of 0-cells
- Component size → output color: size 1→color 3, size 2→color 2, size 3→color 1
- 5-cells stay as 5

### Key formula
For each zero cell: `color = 3 - cnt4_sum`, where:
- `cnt4(r,c)` = count of 4-connected zero neighbors (3x3 conv with cross kernel on zero mask)
- `cnt4_sum(r,c)` = sum of cnt4 values at 4-connected zero neighbors (second 3x3 conv with cross kernel on `cnt4 * zero_mask`)

Verified: cnt4_sum ∈ {0,1,2} for zero cells, giving colors 3,2,1 respectively.

### What I tried
1. **Simple 3x3 zero-count** (`color = 4 - count_zeros_in_3x3`): Fails when separate components are within the same 3x3 window (many mismatches).
2. **Two-conv approach** (cnt4 then cnt4_sum): Correct, but my spec failed at compile with "Incompatible dimensions" on a Mul node — likely a shape mismatch between (1,1,30,30) intermediates and the (1,10,30,30) Concat output, or between scalar constant and tensor.

### Closest partial / failed spec
25-node spec at `spec.json` that:
- Extracts ch0 (zero mask) and ch5 via Slice
- Computes cnt4 = Conv(ch0, cross_kernel), cnt4_z = cnt4*ch0, cnt4_sum = Conv(cnt4_z, cross_kernel)
- Computes mask1/2/3 via Sub/Relu/Mul chains
- Concats [zero, mask1, mask2, mask3, zero, ch5, zero×4] along axis=1

**Failed with**: `[ShapeInferenceError] Incompatible dimensions` on a Mul node. Likely the scalar `one` constant (dims []) can't broadcast with a (1,1,30,30) tensor in ONNX, or a Slice output shape is wrong. Fix: make `one` a (1,1,1,1) tensor `[1.0]` instead of a scalar, and verify all Slice output shapes.

### Next steps
1. Fix the shape error: change `one` constant from `dims: []` to `dims: [1,1,1,1]` with value `[1.0]`
2. Verify Slice outputs have correct 4D shapes
3. Re-compile and score
4. Use `golf_search` to optimize cost (current approach likely ~55K; target < 7329)
5. Consider alternative cheaper constructions: the current working solution at cost 7329 likely uses a very compact approach — check `similar_solutions` for task283 (cost 910, single Conv) patterns

### Important context
- Current best cost to beat: **7329**
- The task uses only colors 0 and 5 in input, outputs 1/2/3/5
- Max component size is 3 (verified across all examples)
- The rule generalizes to any grid size (not just 10×10)

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_11) Op (Mul) [ShapeInferenceError] Incompatible dimensions", "accepted": false}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Output node must have exactly one input.
- 2. submit: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_11) Op (Mul) [ShapeInferenceError] Incompatible dimensions
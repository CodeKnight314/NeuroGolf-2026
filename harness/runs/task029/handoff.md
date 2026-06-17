# Handoff — task029

solved: False

## Synthesis
## Task 029: Crop interior of largest separator-color rectangle

### Verified Rule (266/266 all_match via check_rule)
For each color 1-9, find its bounding box. Check if border rows/cols have ≥ half the frame width/height of that color. Pick the color with the highest max_row_count among valid frames. Return the interior (r1+1:r2, c1+1:c2).

### What was attempted
1. **Rule derivation**: Rule fully verified with check_rule at 266/266. The Python transform is correct.
2. **JSON spec v1** (118 nodes, from prior agent): Had a duplicate node `src_r_30`. After removing the duplicate, got ShapeInferenceError "Incompatible dimensions" on the Add node - likely because the duplicate removal broke a downstream reference (node at idx=104 was referenced by `flat_idx` but the first `src_r_30` at idx=99 was the one being used).
3. **JSON spec v2** (107 nodes, built from scratch): Built cleanly with compile_graph format. Hit two issues:
   - First: "Graph must have exactly one Input node (found 0)" - fixed by replacing Identity wrapper with proper `{"kind": "input"}` node
   - Second: "Node id 'output' is reserved" - fixed by renaming to `final_out` with kind=output
   - **Never compiled successfully** - time ran out before compile_score could be called on v2

### Closest partial
- The v2 spec was never compiled (ready:false). The prior agent's best was arc_gen 250/266 on a 140k-cost graph (wrong crop boundaries for a frame with color-1 border).

### Concrete next steps (NEXT MODEL: DO THIS)
1. **Fix spec_v2.json**: Change `{"id": "final_out", "kind": "output", "inputs": ["out"]}` - this should work. Run compile_score on spec_v2.json.
2. **If dimension errors**: The likely issue is that `oh` and `ow` are scalars (from Gather of (1,10) by scalar index → scalar). The `Less` comparison `arange_r4 < oh` may fail due to broadcasting. Fix: after Gather, unsqueeze oh/ow to (1,1,1,1) for proper broadcast with (1,1,30,1) and (1,1,1,30).
3. **If Gather axis issues**: The `in2d` reshape to (10,900) + Gather with flat indices should work per-channel. Verify the Gather output is (10,900) then reshape to (1,10,30,30).
4. **Cost target**: Current solution costs 61542. The v2 approach uses ~60 nodes with one (10,900) intermediate (36KB) + small tensors. Should be well under target.
5. **If all else fails**: Build directly with onnx.helper in run_python (avoid JSON spec issues), then pass the .onnx file path if possible, or convert to spec format.


## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_101) Op (Add) [ShapeInferenceError] Incompatible dimensions"}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (safe_name_101) Op (Add) [ShapeInferenceError] Incompatible dimensions
- 2. compile_score: ready=False cost=None err=Graph must have exactly one Input node (found 0).
- 3. compile_score: ready=False cost=None err=Node id 'output' is reserved.
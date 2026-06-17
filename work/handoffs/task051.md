# Handoff — task051

solved: False

## Synthesis
TASK 051 - Rule: find marker (color with exactly 1 pixel), compute bbox of all colored pixels, determine center, find direction to bbox edge, draw ray from shape boundary to grid edge in that direction. Rule verified 265/265 via check_rule. 

KEY BUG in graph: ray bounds extend to row/col 29 instead of clamping to grid boundary. The grid occupies top-left H×W but H,W are data-dependent. Need to compute grid_last_row and grid_last_col from ALL 10 channels (not just ch1-9) via ReduceMax(in, axes=[1]) → grid_mask, then project + ArgMax for bounds. Then Min(ray_bound, grid_last) to clamp.

CONSTRUCTION PLAN (verified correct rule, 109 nodes, cost ~114K before fix):
1. Foreground mask: Conv 1×1 summing ch1-9 → fg (1,1,30,30)
2. Bbox: ReduceMax projections + ArgMax with (29-arange) trick for first/last nonzero
3. Grid boundary: ReduceMax ALL channels → grid_mask, project + ArgMax for last row/col
4. Center = (r0+r1)/2, (c0+c1)/2
5. Marker: cnt=ReduceSum per-channel, count==1 detection, Mul with input + ReduceSum to spatial mask, then ReduceMax+ArgMax for position
6. Direction: dx=mcol-cc, dy=mrow-cr, |dy|>|adx| → vertical; marker_below → UP, else DOWN
7. Ray bounds: vertical [above*(r1+1), min(below*(r0-1)+above*29, grid_last_row)]; horizontal analogous with cols
8. Spatial masks: row==mrow AND col in [h_lo,h_hi] for horz; col==mcol AND row in [v_lo,v_hi] for vert
9. Combine with is_vert/is_horz selection → ray mask
10. Output: input + ray*(marker_oh - ch0_oh)

COST ISSUES: ~114K before grid-boundary fix (109 nodes, many (1,1,30,30) intermediates). Current solution at 22066 uses Conv+Where with ~40 nodes. My approach has too many intermediates.

NEXT STEPS: Add Min for grid boundary clamping (fixes the 133/261 failures), then golf to reduce intermediates. Alternatively, use the existing 40-node Conv+Where architecture pattern as reference - it uses a single Conv with large kernels to detect all geometry, then Where to draw the ray. That's much more efficient than my node-per-step approach.

## Best partial seen
- arc-gen/agi pass fraction: 0.4906
- best score: {"ready": false, "cost": 114334, "points": 13.353120731633242, "params": 147, "memory": 114187, "arc_agi": {"right": 2, "wrong": 2}, "arc_gen": {"right": 128, "wrong": 133}, "error": null, "target_cost": 22066, "cheaper": false, "fail_example": {"input": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 3, 2, 3, 3, 0, 0, 0, 0, 0], [0, 0, 0, 3, 3, 3, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], "expected": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 3, 2, 3, 3, 0, 0, 0, 0, 0], [0, 0, 0, 3, 3, 3, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]], "predicted": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 3, 2, 3, 3, 0, 0, 0, 0, 0], [0, 0, 0, 3, 3, 3, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0], [10, 10, 10, 10, 2], [10, 10, 10, 10, 2], [10, 10, 10, 10, 2], [10, 10, 10, 10, 2], [10, 10, 10, 10, 2], [10, 10, 10, 10, 2], [10, 10, 10, 10, 2], [10, 10, 10, 10, 2], [10, 10, 10, 10, 2], [10, 10, 10, 10, 2], [10, 10, 10, 10, 2], [10, 10, 10, 10, 2], [10, 10, 10, 10, 2], [10, 10, 10, 10, 2], [10, 10, 10, 10, 2]]}, "diff": "size mismatch: expected 15x12, got 30x12"}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=133225 err=None
- 2. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type parameter (T) of Optype (Add) bound to different types (tensor(int64) and tensor(float) in node (safe_name_52).
- 3. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Add, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in rank: (5) vs (4)

- 4. compile_score: ready=False cost=161242 err=None
- 5. compile_score: ready=False cost=None err=Memory could not be measured: [ShapeInferenceError] Inference error(s): (op_type:Add, node name: output): [ShapeInferenceError] Inferred shape and existing shape differ in rank: (5) vs (4)

- 6. compile_score: ready=False cost=114334 err=None
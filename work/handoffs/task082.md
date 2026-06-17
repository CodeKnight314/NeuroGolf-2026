# Handoff — task082

solved: False

## Synthesis
TASK 082 — CONFIRMED RULE (265/265 via check_rule): All sources are in row 0 (all 265 train+test+arc-gen examples). Even rows (0,2,4,...) copy row 0 exactly. Odd rows (1,3,5,...) spread each colored pixel at column c to both columns c-1 and c+1 (i.e., odd_row[c] = row0[c-1] + row0[c+1], with boundary clamping to 0). Grid is always 6 rows, width varies 5–15.

CONSTRUCTION ATTEMPT: Single depthwise Conv (group=10, kernel [10,1,6,3], pads [5,1,0,1]) with zigzag kernel [[1,0,1],[0,1,0],[1,0,1],[0,1,0],[1,0,1],[0,1,0]]. Verified correct in raw ORT inference (each channel stays isolated). However, `run_single` via the scoring pipeline shows "11" (multiple channels active) at odd-row positions — the model is correct in isolation but fails through `sanitize_model`/`run_network`/`convert_from_numpy`. Full 10×10×6×3 non-grouped Conv (block-diagonal kernel) has the same issue. Root cause unknown — possibly `sanitize_model` renames tensors in a way that breaks the graph, or the Conv kernel indexing gets corrupted.

ALTERNATIVE APPROACHES TO TRY:
1. **Multi-op spec (no Conv):** Slice row 0 → (1,C,1,W). Create left-shift = Slice(row0, cols 1..W) + Pad(right=1). Create right-shift = Pad(left=1) + Slice(row0, cols 0..W-1). Odd pattern = Add(left, right). Tile both patterns to height H. Create even/odd mask from coordinates. Output = even_pattern * even_mask + odd_pattern * odd_mask.
2. **Depthwise Conv with explicit pad:** Use Pad op first (FLOAT-only, adds 5 zeros above, 1 left, 1 right), then Conv with no padding and kernel [10,1,6,3]. This avoids the pads attribute entirely.
3. **Check compile_graph output:** The issue may be that `compile_graph` adds an intermediate Cast or modifies the graph. Build the ModelProto directly with onnx.helper (set opset 14, ir_version=10) and pass to `evaluate()` or `compile_score` via a spec that `compile_graph` doesn't mangle.

SUGGESTED NEXT STEPS: First debug why the Conv fails through the pipeline — build the model with onnx.helper, run `sanitize_model` on it, then run through ORT to see if sanitize breaks it. Then try approach #2 (Pad + Conv without padding attrs) as it may survive sanitize. The cost floor is ~180 params, 0 memory = ~15 points if a single Conv can be made to work.

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 180, "points": 19.807043149109788, "params": 180, "memory": 0, "arc_agi": {"right": 0, "wrong": 3}, "arc_gen": {"right": 0, "wrong": 262}, "error": null, "target_cost": 9716, "cheaper": true, "fail_example": {"input": [[0, 0, 3, 0, 0, 0, 6, 0, 0, 7, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], "expected": [[0, 0, 3, 0, 0, 0, 6, 0, 0, 7, 0, 0], [0, 3, 0, 3, 0, 6, 0, 6, 7, 0, 7, 0], [0, 0, 3, 0, 0, 0, 6, 0, 0, 7, 0, 0], [0, 3, 0, 3, 0, 6, 0, 6, 7, 0, 7, 0], [0, 0, 3, 0, 0, 0, 6, 0, 0, 7, 0, 0], [0, 3, 0, 3, 0, 6, 0, 6, 7, 0, 7, 0]], "predicted": [[0, 0, 3, 0, 0, 0, 6, 0, 0, 7, 0, 0], [0, 11, 0, 11, 0, 11, 0, 11, 11, 0, 11, 0, 0], [0, 0, 11, 0, 0, 0, 11, 0, 0, 11, 0, 0, 0], [0, 11, 0, 11, 0, 11, 0, 11, 11, 0, 11, 0, 0], [0, 0, 11, 0, 0, 0, 11, 0, 0, 11, 0, 0, 0], [0, 11, 0, 11, 0, 11, 0, 11, 11, 0, 11, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]}, "diff": "size mismatch: expected 6x12, got 11x12; cell(1,1) expected 3, got 11 (too many: >1 channel >0); cell(1,3) expected 3, got 11 (too many: >1 channel >0); cell(1,5) expected 6, got 11 (too many: >1 channel >0); cell(1,7) expected 6, got 11 (too many: >1 channel >0); cell(1,8) expected 7, got 11 (too many: >1 channel >0); ...24 cells differ in the overlapping region"}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=180 err=None
- 2. compile_score: ready=False cost=180 err=None
- 3. compile_score: ready=False cost=1800 err=None
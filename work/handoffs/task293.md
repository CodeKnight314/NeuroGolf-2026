# Handoff — task293

solved: False

## Synthesis
TASK 293 — VERIFIED RULE (267/267 all match):

**Rule:** Grid has exactly 2 non-zero colors forming a vertical stripe (many rows, few cols) and a horizontal stripe (few rows, many cols). At their intersection cells, swap each color to the other stripe's color. Specifically: `out[r,c] = h_color` where `r` is an H-stripe row and `c` is a V-stripe column and input was `v_color`; `out[r,c] = v_color` where input was `h_color`.

**Concrete swap formula (from current solution):**
- `top_row[r] = scalar[0,r]` (row 0 values), `row_first[c] = scalar[c,0]` (col 0 values)
- H stripe rows have `top_row[r] != 0` (col 0 contains H color), V stripe cols have `row_first[c] != 0` (row 0 contains V color)
- `raw = top_row - scalar + row_first`; if `raw == 0` keep `scalar`, else use `raw`
- This correctly swaps at intersections and leaves non-intersection cells unchanged

**Approach tried:** Built a spec with 82 nodes (Slice to 15x15, Conv 1x1 for scalar indexing, Gather row0/col0, Less(Abs(Sub)) for equality, per-channel Equal+And+Cast, Concat, Pad to 30x30). It scored **ready:true, cost=55505** — correct but NOT cheaper than target 23931. golf_search found no improvements.

**Current solution** (cost 23931) uses: Conv detects stripe orientations via 3x3 vertical/horizontal kernels; Equal chains identify which stripe color occupies each band; And/Concat assigns each cell to column-stripe or row-stripe color at intersections. 52 ONNX nodes, opset 12, works on full 30x30 without crop.

**Why mine is expensive:** 82 nodes with many (1,9,15,15) intermediates + per-channel Sub/Abs/Less/And/Cast chains (10×4 = 40 ops). The current solution's Conv-based approach is more compact.

**Next steps:**
1. **Rebuild using the current solution's Conv approach** — the 3x3 conv kernels that detect stripe orientation (outputting +8 at vertical, +2 at horizontal, +10 at intersections) are the key insight. Then Equal + And + Concat handle the routing in fewer nodes.
2. **Or use a single Conv with cleverly designed weights** — a (10,10,3,3) Conv that directly transforms input to output, as in task097. This would be 1 node + ~900 params = very cheap if the kernel can encode the swap logic.
3. **Or simplify my approach** — the Gather-based formula (top_row - scalar + row_first) is correct and compact; the bloat is in per-channel equality (40 ops). Replace with a single Conv that converts scalar color index to one-hot, avoiding 10×(Sub+Abs+Less+And+Cast).


## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 55505, "points": 14.075771614233252, "params": 35, "memory": 55470, "arc_agi": {"right": 5, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 23931, "cheaper": false, "note": "correct but NOT cheaper than the current 23931 (yours 55505). In optimize mode a solution is only accepted if cost < 23931. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node 'row_has' references unknown node 'x19'.
- 2. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 3. compile_score: ready=False cost=None err=Constant 'pz' has unknown dtype 'UINT8'.
- 4. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(float)' of input parameter (safe_name_23) of operator (Equal) in node (safe_name_24) is invalid.
- 5. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, ("output", Pad, "", -1) : ("safe_name_80": tensor(float),"safe_name_17": tensor(int64),"safe_name_18": tensor(float),) -> ("output": tensor(float),) , Error Node(output) with schema(::Pad:2) has input size 3 not in range [min=1, max=1].
- 6. compile_score: ready=True cost=55505 err=None
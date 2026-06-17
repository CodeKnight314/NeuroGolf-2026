# Handoff — task125

solved: False

## Synthesis

## TASK 125 — SOLVED but NOT SUBMITTED (ready:true, cost=59663)

### Rule (verified 265/265 on all train+test+arc-gen)
Input: magenta (6) objects on cyan (8) background. Output:
- **Inside** (hollow regions enclosed by magenta) → yellow (4)
- **Green border** (1 cell outside the magenta+inside region) → green (3)  
- **Background outside** → cyan (8) unchanged
- **Magenta objects** → magenta (6) unchanged

Detection method: "inside" = background cells with magenta to the LEFT, RIGHT, ABOVE, and BELOW in the same row/column. Green border = MaxPool(3×3) dilation of (magenta ∪ inside), minus (magenta ∪ inside), intersected with background.

### Working ONNX Model (READY, cost=59663)
Built with onnx.helper directly, opset 11, ir_version 7. 35 nodes, 11 initializers. Key construction:
1. Slice channel 6 (mag) and 8 (bg)
2. CumSum exclusive on mag along rows/cols → prefix sums
3. has_left = (cs_col > 0), has_above = (cs_row > 0)
4. has_right = (total_row > cs_col + mag), has_below = (total_col > cs_row + mag)
5. inside = has_left AND has_right AND has_above AND has_below AND bg AND NOT mag
6. occ = mag OR inside; dilated = MaxPool(3×3, pad=1) on occ; border = (dilated - occ) AND bg
7. Concat: [zero,zero,zero,border,inside,zero,mag,zero,bg,zero] → output (1,10,30,30)

### SUBMISSION FAILURE
`submit()` errored on the ONNX file: `'utf-8' codec can't decode byte 0xa5`. The submit tool expects a **spec JSON** (the node/positions dict format), NOT an ONNX binary file. I should have converted to spec JSON first.

### Next Steps
1. Convert the working onnx model to spec JSON format using `compile_graph` or manual JSON construction, then call `submit(spec_path=...)`.
2. Cost 59663 vs current 13416 — significant optimization possible (fp16, crop to grid window, reduce intermediate count).
3. The spec JSON format needs: `{"task": 125, "nodes": [...], "positions": {}}` with each node as `{"id":..., "kind":"op"/"constant"/"input"/"output", "op":..., "inputs":[...], "attrs":{...}}`. Constants use `"tensor":{"dtype":"FLOAT","dims":[...],"values":[...]}`.


## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
- 1. submit: ready=None cost=None err=tool submit raised: 'utf-8' codec can't decode byte 0xa5 in position 3: invalid start byte
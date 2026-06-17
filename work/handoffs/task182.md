# Handoff — task182

solved: False

## Synthesis
## Task 182: Recolor blue shapes matching gray-frame template

### Rule (verified all 267/267 via check_rule)
1. Find proper rectangular gray (5) frames in the grid
2. Extract template color = any color inside frame that is NOT 0, 1, or 5
3. Extract template shape (normalized positions of template cells)
4. Find blue (1) connected components OUTSIDE all frames
5. If a blue component's normalized shape matches the template shape exactly, recolor it to template color

### Verified working ONNX model
- Path: `/tmp/ng/canon_extract/task182.onnx` — passes all 267 examples
- Cost: 47587 (1039 params, 46548 memory)
- 136 nodes, uses fp16, Conv+ConvTranspose for frame detection & shape stamping, 10 shape variant detectors

### Key facts discovered
- All frames are 7×7 (gray border pattern)
- Only 3 template shapes exist across all 267 examples: cross (5 cells, 3×3), 2×3 rectangle (6 cells), 3×3 block (9 cells)
- Template colors are only 2 and 3
- Shape signature = (size, height, width) uniquely identifies each shape

### Approaches tried
1. Extracted existing model to spec JSON — had fp16/fp32 type mismatch errors when compiling
2. Planned a cheaper (1,1,30,30) single-channel pipeline using combined Conv kernels for shape detection + ConvTranspose spreading — estimated ~43K cost but never built/tested
3. Rule verified via scipy.ndimage connected components (not expressible in ONNX directly, but the Conv-based pattern matching approach IS expressible)

### Concrete next steps for cheaper graph
Build minimal pipeline:
1. Slice ch1 (blue), ch5 (gray) → (1,1,30,30) fp16 each
2. Conv(ch5, frame_border_7x7) + ConvTranspose for interior detection
3. Detect template shape via ReduceSum/ReduceMax on template channel inside frames
4. Single Conv(blue, combined_kernel(3,1,3,3)) for cross/block/rect detection simultaneously
5. ConvTranspose for spreading cross and rect single-point detections
6. Boolean match = (cross_spread·is_cross + block·is_block + rect_spread·is_rect)·outside_frame·blue_mask
7. output = input + match·delta_vec(1,10,1,1) where delta=[0,-1,c2flag,c3flag,...,0]
8. Name final Add as output (0 memory). Target: ~25-30K cost.

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type parameter (T) of Optype (Conv) bound to different types (tensor(float16) and tensor(float) in node (safe_name_54)."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type parameter (T) of Optype (Conv) bound to different types (tensor(float16) and tensor(float) in node (safe_name_54).
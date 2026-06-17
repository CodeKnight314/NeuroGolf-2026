# Handoff — task182

solved: False

## Synthesis
## Task 182: Recolor blue shapes matching gray-frame template

### Rule (VERIFIED 267/267 via check_rule — DO NOT CHANGE)
1. Find rectangular gray (5) frames: connected component of 5s forming a full border with no 5s in interior. All frames are 7×7.
2. Extract template: the non-0, non-5 color inside the frame. Template shape = tight bounding box of that color's cells inside the frame interior.
3. Find blue (1) connected components OUTSIDE all frames.
4. If a blue component's normalized shape (argwhere of its bbox) matches any template shape exactly, recolor that entire blue component to the template color.

### 10 distinct template shapes found across 267 examples:
- 5-cell cross (3×3), 6-cell 2×3 rect, 9-cell 3×3 block, 3-cell 3×1 col, 4-cell 4×1 col, 8-cell 3×4, 7-cell 4×4 cross, 9-cell 3×5 T-shape, 4-cell 1×4 row, 12-cell 4×4 diamond. Template colors: 2 or 3.

### Existing working solution
- Path: `/tmp/ng/canon_extract/task182.onnx` — passes ALL examples
- Cost: 47587 (1039 params, 46548 memory)
- 136 nodes (fp16), uses Conv+ConvTranspose for frame detection & shape stamping, 10 shape variant detectors via Equal/And/Or chains
- Op counts: 41 And, 32 Equal, 14 Cast, 12 Or, 11 Slice, 6 Greater, 6 ReduceSum, 4 ReduceMax, 2 Conv, 2 ConvTranspose, 2 Concat, 1 Clip, 1 Where, 1 Pad, 1 Not

### What I tried this session
1. **check_rule with scipy.ndimage**: Found correct rule, verified 267/267. ✅
2. **Extract existing ONNX to spec JSON**: Hit two issues — (a) node named "output" is reserved, (b) float16/float32 type mismatch in Conv when re-exporting. Neither was resolved.
3. **golf_search**: Failed with UTF-8 decode error on the ONNX file.
4. **Build fresh graph from scratch**: Started but ran out of time before producing a compilable spec.

### Key obstacle preventing cheaper solution
The type mismatch (fp16 weights in Conv with fp32 input) prevents directly extracting/recompiling the existing model through the spec compiler. Two paths forward:

**Path A (fix extraction):** Convert all initializers to fp32 before exporting to spec JSON, OR build the spec graph using onnx.helper with opset≥13 ensuring all Conv inputs are same type. The existing graph structure is sound — just needs type-cleaning.

**Path B (fresh cheaper build):** Build from scratch using a simpler pipeline:
- Detect 7×7 frames via single Conv (kernel matches gray border minus interior pattern)
- For each frame interior, compute template shape hash via ReduceSum on coordinate-weighted template mask
- Detect blue components via iterated MaxPool flood-fill (per playbook: ~10 iterations of 3×3 MaxPool with Where(mask, pooled, -999))
- For each blue component, compute shape hash and compare to template hash via Less(Abs(hash_diff), 0.5)
- Recolor matching components: output = input + recolor_mask * delta_channel_selector

Path B could potentially halve the node count by replacing 41 And + 32 Equal chain with hash-based comparison.

### Concrete next steps
1. Try Path A first (fastest): load existing .onnx, cast ALL initializer arrays to float32, re-export to spec JSON, fix "output" reserved name, compile_score. This alone might get a working submission at same cost.
2. For cost reduction: identify which of the 136 nodes produce the heaviest intermediates via cost_breakdown, then target those for simplification.
3. Path B if Path A doesn't improve cost: build Conv-based frame detector + shape-hash matcher as described above.

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type parameter (T) of Optype (Conv) bound to different types (tensor(float16) and tensor(float) in node (safe_name_54)."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Type Error: Type parameter (T) of Optype (Conv) bound to different types (tensor(float16) and tensor(float) in node (safe_name_54).
# Handoff — task368

solved: False

## Synthesis
## Task 368 - Clear Colors / Stamp Template

### Rule (VERIFIED - 265/265 pass via check_rule)
- Filler color is ALWAYS 5 (gray). Template is the non-black, non-5 region.
- Each rectangular block of color 5 gets replaced with the template pattern, maintaining same relative position within the block.
- All blocks have identical dimensions to the template. Blocks are separated by ≥1 non-5 row/col.
- For each 5-cell at (r,c) in a block starting at (r0,c0): output[r,c] = template[r-r0, c-c0]

### Current Solution
- Cost: 30032. Uses ArgMax+Slice+MatMul approach.
- Trick: "ArgMax finds template bounding box; Slice extracts template; MatMul+Transpose stamps it onto each 5-region detected by row/col ReduceSum; Pad finalizes output."

### Cheaper Approach I Was Building (NOT YET TESTED)
Compute relative position via **unrolled scan** (NOT shift-and-AND which costs ~33KB):
- `rel_r(r,c) = filler[r,c] * (rel_r(r-1,c) + 1)` — unroll for r=0..9 along axis 2
- `rel_c(r,c) = filler[r,c] * (rel_c(r,c-1) + 1)` — unroll for c=0..9 along axis 3  
- Each unroll: 9 Slice+Add+Mul (small 1×10 or 10×1 intermediates) + Concat = ~760 bytes each
- Find template top-left (tr0,tc0) via ReduceMax on non-black/non-5 channels + ArgMax
- src_row = tr0 + rel_r, src_col = tc0 + rel_c
- 2D lookup: Flatten input to (1,10,100), flat_idx = src_row*10+src_col, Cast→int64, Gather, Reshape back
- Where(filler_bool, gathered, original) then Pad to 30x30
- Estimated cost ~29.7KB (beats 30032)

### Next Steps
1. Build the full ONNX graph using onnx.helper in run_python (opset 14)
2. Test with lab.scorer.evaluate on all examples
3. Convert to spec JSON if passing, run compile_score
4. Use golf_search to squeeze further
5. If Gather is too expensive, try the float16 variant for consecutive-count intermediates

### All grids are 10×10. Filler always color 5. 265 total examples (2 train, 1 test, 262 arc-gen).

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
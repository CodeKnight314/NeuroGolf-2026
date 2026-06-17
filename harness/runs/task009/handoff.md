# Handoff — task009

solved: False

## Synthesis
## Task 009 — Grid cell propagation (fill empty cells between same-colored cells in same row/column)

### Rule (verified 265/265 via check_rule — EXACT)
Grid has a grid-line color forming complete rows/columns partitioning into cells. For each non-grid color appearing in 2+ cells in the same row or column, fill all empty cells between leftmost/rightmost (or topmost/bottommost) occurrences with that color. One pass is sufficient.

### What was tried
1. **Python transform** (`def transform`): Verified correct on all 265 examples via check_rule.
2. **ONNX graph via onnx.helper**: Built Slice→MatMul(prefix/suffix sums)→Min/Max(fill detection)→ConvTranspose(expand)→output. **FAILED**: ConvTranspose with stride=3, kernel=2, output_padding=1 only covers 2 of every 3 rows/cols — grid lines (every 3rd row/col) receive ZERO values, producing 204+ diffs per example.

### Existing solution at cost 58372
A previous run found a working solution (ready:true, cost=58372) using fp16 intermediates via onnx.helper. It's in the current spec.json (21 nodes) but the spec compiler can't build ConvTranspose with output_padding. The onnx.helper path works but uses fp16 constants which the spec compiler rejects.

### Concrete next steps
1. **Fix the expansion**: Replace ConvTranspose with a method that covers ALL 30 positions, not just 2/3. Options:
   - **Transpose+Pad approach**: Tile each cell value to its 2x2 block, then Insert grid lines via Concat/Add with a grid-line mask
   - **Reshape+Tile**: Reshape cells (10,10) → (10,10,1,1) then Tile to (10,10,2,2) then Reshape to fill 30x30
   - **Simplest**: Use the Slice cells → compute fill → then rebuild the full grid by writing cell values back to positions (3i,3i+1)×(3j,3j+1) and grid color to position (3i+2) via a (1,10,30,30) mask + Where/Mul
2. **Build with onnx.helper** (spec compiler can't handle ConvTranspose output_padding). Save as .onnx, verify with ort, then use compile_graph to wrap it.
3. **Use fp16** to halve memory cost and beat 58372 (the working solution at 58372 uses fp16).

### Key architecture (keep)
- Slice cells at stride 3 → (1,10,10,10)
- MatMul with L/U for prefix/suffix sums → fill detection
- Min/Max for row+col fill
- Need a NEW expansion step to go from (1,10,10,10) back to (1,10,30,30) that covers all positions including grid lines


## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
# Handoff — task218

solved: False

## Synthesis
## Task 218: Grid Block Downsampling

### Verified Rule (check_rule ALL 266/266 match)
The input is a grid of rectangular solid-color blocks separated by color transitions. The output is a small grid (up to 3x3) where each cell is the color of the corresponding block.

**Algorithm:**
1. Row boundaries = union of all rows where ANY column has a non-bg-to-non-bg color transition (g[r,c] != g[r-1,c] when both are non-bg)
2. Col boundaries = union of all cols where ANY row has a non-bg-to-non-bg color transition
3. Row starts = first non-bg row in each row segment (between boundaries)
4. Col starts = first non-bg col in each col segment
5. Output[i][j] = input[row_starts[i]][col_starts[j]]

Max output is 3x3. Distribution: (3,2)=72, (3,3)=64, (2,2)=64, (2,3)=62 out of 262 arc-gen examples.

### Current Solution (cost 16484)
Uses opset 11 (CumSum). Key structure: Conv(1x1) to assign color indices → Slice to grid region → ReduceSum for row/col projections → Greater for occupancy → Sub+Mul for squared differences detecting color transitions → CumSum for segment IDs → Equal+Where to extract per-segment data → ArgMax to find start positions → GatherND to sample colors → OneHot+Concat to assemble output.

### Attempts & Outcomes
1. **Opset-10 approach with ArgMax+Equal+Slices**: Tried building without CumSum. The problem: ArgMax output is int64 (7200 bytes for 30x30), plus 4 int32/int64 slices (3480-6960 bytes each) for color comparison. Intermediate cost alone exceeds ~22000 bytes, which is already above the 16440-byte memory budget. Cannot beat 16484 with this approach.

2. **One-hot channel intermediates**: Working with (1,10,H,W) tensors costs 34800+ bytes each. Prohibitively expensive.

### Key Blocking Issue
The spec compiler (`compile_score`) only supports opset-10 ops — CumSum (opset 11) is rejected. The current solution was built via a different pipeline (onnx.helper with opset 11). To improve cost, you need EITHER:
- **Path A**: Build via `onnx.helper` with opset 11+ (CumSum allowed), test via preloaded `evaluate()`, and find the submission path that accepts opset 11 ONNX models directly (bypass spec compiler).
- **Path B**: Rewrite entirely in opset-10, finding a way to implement segment detection without CumSum that stays under 16440 bytes of intermediates. The main cost challenge is ArgMax (int64, 7200B) + 4 color-comparison slices (~14000B).

### Concrete Next Steps
1. Check if submit/compile_score can accept an ONNX file path directly (not a spec JSON) — the current 16484 solution exists as ONNX, so there must be a submission path.
2. If Path A works: build a cheaper opset-11 ONNX via onnx.helper, verify with `evaluate`, submit.
3. If only Path B: try fusing the Conv-based approach from the existing solution (Conv assigns channel index to each cell, avoiding the expensive ArgMax), but reimplement the segment-finding logic using only opset-10 ops (Where + coordinate arithmetic instead of CumSum).

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 3. compile_score: ready=False cost=None err=Node 'v63' uses unknown op 'CumSum'.
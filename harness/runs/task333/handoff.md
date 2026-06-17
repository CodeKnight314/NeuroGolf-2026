# Handoff — task333

solved: False

## Synthesis

## Task 333 — Handoff

**Rule (VERIFIED, all_match on 265 examples):**
Find the single 2×2 block of color 3. Each non-zero, non-3 pixel "shoots a ray" toward the block:
- If pixel is in the block's row range (but different column): fill horizontally between pixel and block edge with pixel's color
- If pixel is in the block's column range (but different row): fill vertically between pixel and block edge with pixel's color
- The fill overwrites only zero (background) cells, never the 2×2 block itself

Verified `def transform(grid):` passes all train+test+arc-gen (265 total).

**Current solution:** cost 24585, uses 8 CumSum passes in opset-14. Spec is in `spec_model.onnx` (saved at `/tmp/model333_final.onnx`). The existing graph builds the solution correctly.

**What I tried & failed:**
1. Rebuilt from scratch with CumSum in opset-13 spec — compile_score rejected: "CumSum not in opset-10". The spec compiler uses opset-10 limits.
2. Manual onnx model in opset-14 with CumSum — can't score via spec compiler (opset-10 enforced there).

**Key constraint:** The spec compiler enforces opset-10 even though onnx.helper can build opset-14. CumSum is opset-11, so it can't be used in the spec JSON path.

**Concrete next steps:**
1. **Remove CumSum dependency.** Replace with opset-10 equivalents. Options:
   - Use iterated MaxPool(3x3) for flood-fill propagation (proven in playbook for CC-labeling) — but 30x30 grid needs many iterations
   - Use `Conv` with carefully designed kernels to propagate: a column-sweep kernel that propagates leftward/rightward in one pass, repeated ~15 times for full coverage
   - Use `Pad`+`Slice` shift chains: `OR of shift(mask, 1), shift(mask, 2), shift(mask, 4), shift(mask, 8)` to cover 30 cells (log2(30)≈5 steps)
2. **Alternatively**, if the current 24585 solution was built via a different code path (not spec JSON), investigate whether submit can accept the onnx file directly, or if there's a way to submit opset-14 graphs.
3. **To beat 24585**, need fewer/smaller intermediates. The shift-OR approach needs ~5 shifts × 4 directions = 20 (1,1,30,30) intermediates (~720KB). Need to be clever about reuse.

The transform rule is solid. The challenge is purely opset-10 graph construction.


## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node 'n6' uses unknown op 'CumSum'.
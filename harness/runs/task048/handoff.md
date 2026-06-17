# Handoff — task048

solved: False

## Synthesis
## task048 — 8-bridge connectivity (cost 4603, need < 4603)

### Rule (VERIFIED 270/270, exact)
Two 2x2 blocks of color 2 exist in the grid. Output 1x1 = **8** iff the blocks are connected by a 4-connected path of non-zero cells, else **0**. 8-conn gives identical results (verified). Grids ≤ 8×8. Colors: only 0, 2, 8.

### Current solution approach (from notes, cost 4603)
- Crop ch2/ch8 to 8×8 f16
- Block A = 2×2 band at first 2-cell (ArgMax row profile → ArgMax that row)
- B = ch2 − A
- Flood: Min(Conv(s, cross3×3 center=1), ch8) ×11 iterations
- Hit = ReduceMax(dilate(s) × B) > 0
- Output = e0 + (e8−e0) × hit; free Pad

### What I tried
1. Verified rule with 4-conn BFS → 270/270 ✓
2. Verified 8-conn BFS also → 270/270 ✓ (allows MaxPool 3×3 for cheaper flood)
3. Attempted to build optimized spec from scratch but got stuck in analysis — never produced a working spec JSON to test with compile_score.

### Cheapest construction I designed (NOT yet tested)
- Slice ch2, ch8 directly from input to (1,1,8,8) — avoids 2560B cropped intermediate
- Block A via: ReduceSum→ArgMax(row) → mask row → ReduceSum→ArgMax(col) → position one-hot → MaxPool 3×3 seed dilate → AND ch2
- Flood: Conv(cross3×3, center=1) + Min(ch8) × **8 iterations** (8-conn max Chebyshev=7, verified max BFS depth ≤8)
- Hit: MaxPool dilate × block_B → ReduceMax → Greater → Cast → output
- Output: e0 + (e8−e0)×hit → Pad to (1,10,30,30)

### Concrete next steps
1. **Build the spec JSON** in run_python using onnx.helper (faster than hand-writing JSON with 60+ nodes), write to spec.json
2. **compile_score** it — read hint/diff on failure
3. **Key cost lever**: try f16 for intermediates (each (1,1,8,8) drops from 256B to 128B). The playbook says f16 is safe for 0/1 masks, coords ≤30, small sums. If f16 Min/Max fails on local onnxruntime, cast only for Min inputs.
4. **Reduce iterations**: current uses 11, I designed 8. Savings: 3×2×128=768B in f16.
5. **Alternative block detection**: Conv(ch2, ones_2×2) → Greater(3.5) → flatten → ArgMax → one-hot → ConvTranspose(ones_2×2) gives block_A directly. Costs ~10 ops but avoids complex row/col masking.
6. If spec works but cost still > 4603, check if the cropped_input (1,10,8,8)=1280B f16 intermediate can be eliminated by slicing ch2/ch8 directly from input.


## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
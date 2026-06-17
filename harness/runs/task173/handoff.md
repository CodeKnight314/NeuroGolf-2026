# Handoff — task173

solved: False

## Synthesis
## Task 173 - Handoff

### Rule (VERIFIED 266/266 via check_rule - DO NOT CHANGE)
Template-based transform with 4 axes (H, V, D1, D2):
1. **DETECT**: For each non-empty cell with color c, check if opposite neighbors on each axis agree on border color b (b≠0, b≠c). Record template (axis, c, b). Mappings are bijective per axis.
2. **COMPLETE**: For each template (axis, c, b), fill empty cells where both axis-neighbors=b with color c. Priority: H > V > D1 > D2.
3. **STAMP**: For each template (axis, c, b), set empty axis-neighbors of cells with value c to color b. Stamps only apply to cells still empty after completion.

### Verified transform code (check_rule passed)
```python
import numpy as np
def transform(grid):
    g = np.array(grid, dtype=int)
    R, C = g.shape
    p = np.pad(g, 1, constant_values=0)
    templates = set()
    for r in range(R):
        for c in range(C):
            val = g[r, c]
            if val == 0: continue
            ri, ci = r+1, c+1
            for axis, n1, n2 in [('H', p[ri,ci-1], p[ri,ci+1]), ('V', p[ri-1,ci], p[ri+1,ci]),
                                  ('D1', p[ri-1,ci-1], p[ri+1,ci+1]), ('D2', p[ri-1,ci+1], p[ri+1,ci-1])]:
                if n1 == n2 and n1 != 0 and n1 != val:
                    templates.add((axis, val, int(n1)))
    out = g.copy()
    for axis, tc, tb in templates:
        for r in range(R):
            for c in range(C):
                if out[r,c] != 0: continue
                ri, ci = r+1, c+1
                if axis=='H' and p[ri,ci-1]==tb and p[ri,ci+1]==tb: out[r,c] = tc
                elif axis=='V' and p[ri-1,ci]==tb and p[ri+1,ci]==tb: out[r,c] = tc
                elif axis=='D1' and p[ri-1,ci-1]==tb and p[ri+1,ci+1]==tb: out[r,c] = tc
                elif axis=='D2' and p[ri-1,ci+1]==tb and p[ri+1,ci-1]==tb: out[r,c] = tc
    for axis, tc, tb in templates:
        for r in range(R):
            for c in range(C):
                if out[r,c] != tc: continue
                ri, ci = r+1, c+1
                for (dr,dc) in [(-1,0),(1,0)] if axis=='V' else [(0,-1),(0,1)] if axis=='H' else [(-1,-1),(1,1)] if axis=='D1' else [(-1,1),(1,-1)]:
                    nr, nc = r+dr, c+dc
                    if 0<=nr<R and 0<=nc<C and out[nr,nc]==0 and p[ri+dr,ci+dc]==0:
                        out[nr,nc] = tb
    return out.tolist()
```

### Approach: Efficient ONNX graph using MatMul for template routing
The graph (spec.json, 242 nodes) builds:
1. Pad input → (1,10,32,32)
2. Slice 8 neighbors → (1,10,30,30) each
3. Pairs = neighbor1 × neighbor2, zero channel 0
4. Template existence: exists = cell_flat @ pair_flat^T, zero diagonal, threshold > 0.5 → (10,10) per axis
5. fill_onehot = exists @ pair_flat → (1,10,30,30) per axis (using matmul, NOT gather)
6. stamp_onehot = exists^T @ cell_flat → (1,10,30,30) per axis
7. Shift stamp one-hots to neighbors via Pad+Slice
8. Combine fills with priority masking (H>V>D1>D2)
9. Combine stamps with priority masking (only targets cells not filled)
10. output = input + combined_fills + combined_stamps, clipped to [0,1]

### COMPILE ERROR (trivial fix needed)
The spec has a node named "output" which is reserved. **FIX**: Remove the `{"id": "output", "kind": "output", "inputs": ["out"]}` node entirely — the last node's output is automatically renamed to the graph output. Also the last regular node has id "output" which conflicts; rename it to "out_final" or similar.

### Cost estimate
- Params: ~2K (constants: masks, arange, eye complement, slice indices)
- Intermediates: ~40 full-grid (1,10,30,30) tensors ≈ 1.44M bytes (fp32)
- Total: ~1.44M — significantly above current 78195
- **fp16 optimization** would halve memory to ~720K — still above target
- **The existing solution uses QLinearMatMul (int8) which is why it's cheaper at 78195**

### Concrete next steps
1. **Quick fix**: Remove "output" node, rename conflicting id, recompile. This should give a working (but expensive) solution.
2. **To beat 78195**: Must use either (a) fp16 Cast throughout + crop to grid size to reduce intermediates, or (b) a fundamentally different construction that avoids storing all 4 axes' pair/exists/stamp tensors simultaneously. Consider processing axes sequentially and folding intermediate results.
3. **Key cost lever**: The 8 neighbor slices + 4 pair tensors + 4 exists flat + 4 fill/stamp one-hots = ~16 full-grid intermediates. Could be reduced by combining all axes into a single (1,40,30,30) pair tensor and processing at that level.

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
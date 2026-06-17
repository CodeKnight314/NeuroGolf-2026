# Handoff — task143

solved: False

## Synthesis
## Task 143 - Handoff

### Rule (VERIFIED CORRECT on all 266 examples via check_rule)
Find all non-5, non-0 connected components. Compute a 6-feature shape fingerprint per component: (cell_count, spread_r, spread_c, covariance, E[(r-cr)²(c-cc)], E[(r-cr)(c-cc)²]). Find the UNIQUE pair of components with identical fingerprints. Replace the one FARTHER from color 5's centroid with color 5.

### Verified Python implementation
```python
def transform(grid):
    grid = np.array(grid); out = grid.copy()
    c5 = np.where(grid==5); c5_cr, c5_cc = c5[0].mean(), c5[1].mean()
    # CC label via scipy.ndimage.label, then per-component fingerprint
    # Find pair with matching fp, replace farther from c5
```
check_rule returned: right=266, wrong=0, total=266, all_match=True.

### What I tried for graph construction
1. **Color-level fingerprints (no CC labeling)**: FAILED on train 1 because colors 3,4,9 all have the same 2nd-order fingerprint. Fixed by adding 3rd-order moments. Now passes all 266.
2. **Graph spec via manual JSON**: Got bogged down in the complexity of computing centered moments in opset-10. The algebra for 3rd-order centered moments from raw moments produces deeply nested expressions.
3. **Single large Conv approach**: The current solution at cost 19441 likely uses a different, simpler rule or a clever Conv encoding. The dossier says "Conv counts per-object area; ReduceSum+Greater+Equal selects minimum-area object" but pure minimum-area doesn't match the rule I found.

### Key insight for next model
The current solution (cost 19441) may use a DIFFERENT but equivalent rule that's cheaper to express. The dossier's "minimum-area" description is approximate. Consider:
- Could the rule be expressed as: "replace the color whose shape matches exactly one other color's shape, choosing the one farther from color 5"?
- The matching is by exact shape (same relative positions in bbox), not just area/count.
- CC labeling IS feasible via iterated MaxPool per the playbook.
- Alternatively, compute raw moments via MatMul (reshape input to (9,100), multiply by precomputed (100,1) feature vectors), then compute centered moments algebraically. The 3rd-order centered moment formulas are:
  - `m3_21 = (cc*R2*C - R2K*C - 2*cr*cc*R*C + 2*cr*RK*C + cr²*cc*C² - cr²*K*C) / C³`
  - Equivalent: work in the grid window (10×10 via Slice) to keep intermediates small.
- Pairwise fingerprint distance via Unsqueeze+Sub+ReduceSum, then ArgMax of (match_mask × dist_from_5) to pick target channel.
- Final: Where(target_mask, color5_onehot, input), Pad to 30×30 as output.

### Concrete next steps
1. Build the graph using onnx.helper (via run_python) rather than JSON spec - it's easier to debug.
2. Use the Python transform as a reference; create a "faithful twin" in onnx that computes the same thing step by step.
3. Start with the simplest correct version, get ready:true, THEN optimize cost.
4. If the moment-computation approach is too expensive, try the iterated-MaxPool CC-labeling approach instead.

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
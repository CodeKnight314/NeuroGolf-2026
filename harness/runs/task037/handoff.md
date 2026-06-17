# Handoff — task037

solved: False

## Synthesis
## Rule (VERIFIED CORRECT on all 266 examples via check_rule)
For each color c (1-9) that appears exactly twice in the input grid, draw a diagonal line connecting the two dots. The two dots of each color always lie on the same diagonal (|Δrow| = |Δcol|). Fill all cells along that diagonal segment between (inclusive) the two dots.

## Verified via check_rule: all 266 examples pass

## What I tried but didn't complete
I got stuck translating the verified numpy rule into a cheap ONNX graph. I analyzed two approaches:

### Approach 1: Coordinate-based (rejected - too expensive)
Compute per-color scalars (K_ad, K_md, min_r, max_r, variance) via ReduceSum/ReduceMin/ReduceMax on ROW/COL grids, then broadcast-match per cell. Requires ~10+ full-grid (1,10,30,30) intermediates = 360KB+ cost, far exceeding the 24,010 target.

### Approach 2: Conv reach-based (analyzed but not built)
Use 19×19 Conv kernels (group=10) with diagonal masks to compute "up-left reach" and "down-right reach" per channel, Min them to get segments. Needs 4 Conv ops (3610 params each = 14,440 total) + 2 Min + 1 Max = ~38K cost. Still over 24,010.

## Current solution cost: 24,010
Uses: Four Conv kernels (one per diagonal direction), Min, ReduceSum, Sub, Concat.

## Next steps for another model
1. The numpy transform is proven correct — translate it to ONNX directly
2. The cheapest path is likely the Conv reach-based approach but with a 10×10 kernel (not 19×19) since the grid is always 10×10 in all examples — need to verify this assumption on arc-gen
3. Alternative: investigate how the existing 24,010 solution works (4 Conv + Min + ReduceSum + Sub + Concat) and just optimize its constants/structure
4. Key insight: work in (1,10,10,10) not (1,10,30,30) after slicing to grid bounds
5. The rule is simple: for each color with exactly 2 dots on a diagonal, fill the diagonal segment between them

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
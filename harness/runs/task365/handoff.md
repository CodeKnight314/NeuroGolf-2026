# Handoff — task365

solved: False

## Synthesis
## Task 365 - Synthesis

### Rule (VERIFIED CORRECT: 266/266 via check_rule)
Find all 4-connected components of non-zero cells. For each component, check if its bounding box is fully filled (component_size == bbox_area). Among those with fully-filled bboxes, pick the one with the most color-2 cells. Crop that bounding box from the input.

```python
from collections import deque
import numpy as np

def transform(grid):
    g = np.array(grid)
    H, W = g.shape
    occ = (g != 0).astype(int)
    visited = np.zeros_like(occ)
    components = []
    for r in range(H):
        for c in range(W):
            if occ[r, c] == 1 and visited[r, c] == 0:
                queue = deque([(r, c)])
                visited[r, c] = 1
                comp = []
                while queue:
                    cr, cc = queue.popleft()
                    comp.append((cr, cc))
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nr, nc = cr+dr, cc+dc
                        if 0<=nr<H and 0<=nc<W and occ[nr,nc]==1 and visited[nr,nc]==0:
                            visited[nr,nc]=1; queue.append((nr,nc))
                components.append(comp)
    best = None; best_score = -1
    for comp in components:
        rows=[r for r,c in comp]; cols=[c for r,c in comp]
        rmin,rmax=min(rows),max(rows); cmin,cmax=min(cols),max(cols)
        if len(comp) != (rmax-rmin+1)*(cmax-cmin+1): continue
        count2 = sum(1 for r,c in comp if g[r,c]==2)
        if count2 > best_score:
            best_score=count2; best=(rmin,rmax,cmin,cmax)
    rmin,rmax,cmin,cmax=best
    return g[rmin:rmax+1, cmin:cmax+1].tolist()
```

### Key observations
- Grid is always 10x10 embedded in 30x30 one-hot (shape 1,10,30,30)
- Always 2-3 connected components per grid; all happen to fill their bboxes in examples
- Winner is the CC with most color-2 cells; output is that CC's bbox cropped from input
- **CC labeling IS feasible per playbook**: iterative MaxPool(3x3, pads=1) over `Where(mask, -arange(100).reshape(1,1,10,10), -999)`; ~10 iterations suffice

### What was tried (current pass)
- Spent multiple turns analyzing the problem structure without building a graph
- Confirmed the rule via check_rule (266/266)
- Analyzed all 3 train + 1 test examples in detail: confirmed CC structure
- Considered but rejected: density-heuristic (fails on test case), brute-force rectangle enumeration (too expensive at ~255KB vs 26KB budget), zero-row/col partitioning (not sufficient - blocks aren't always separated by global zero rows/cols)
- **Never produced a spec or called compile_score**

### Concrete next steps
1. **Build graph using iterative MaxPool for CC labeling** (playbook-confirmed feasible):
   - Slice input to 10x10: `Slice(input, [0,0,0,0], [1,10,10,10])`
   - Compute occupancy: `ReduceMax(grid, axes=[1], keepdims=1)` → (1,1,10,10)
   - CC labels via 10 iterations of `MaxPool(3x3,pads=1) + Where(occ, pooled, -999)` starting from `Where(occ, -arange(100), -999)`
   - Negate labels → each CC gets unique ID = its min cell index
   - For bbox: propagate min_row/max_row/min_col/max_col via iterative MinPool/MaxPool with occ mask (10 iterations each)
   - CC size: compute via `label_eq[i,j] = (labels_flat[i]==labels_flat[j])`, then `ReduceSum(label_eq, axis=1)` → (100,) → reshape to (1,1,10,10)
   - Color-2 count per cell: same label_eq approach with color2_flat
   - bbox_area = (max_row-min_row+1)*(max_col-min_col+1)
   - is_valid = (cc_size == bbox_area), score = color2_count * is_valid
   - best = ArgMax(score) → gather min_row/max_row/min_col/max_col at that cell
   - Crop via Gather with index vectors, Pad to output size

2. **Alternative cheaper approach**: Since all CCs fill their bboxes, maybe avoid CC labeling entirely by:
   - Using 2D prefix sum + row/col decomposition to find rectangular blocks
   - This might be cheaper than full CC labeling

3. **Use compile_score to test** - the approach from the previous agent (21x CumSum + Equal masks + MatMul) costs 26278 and was never shown; try to replicate or improve it

4. **Cost target**: must beat 26278 bytes. The CC labeling approach may be ~45-65KB which is too much. The CumSum approach was cheaper. Focus on the CumSum-based bbox finding.


## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
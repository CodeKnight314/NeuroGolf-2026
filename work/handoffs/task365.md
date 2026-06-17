# Handoff — task365

solved: False

## Synthesis
## Task 365 - Synthesis

### Rule (VERIFIED CORRECT: 266/266 via check_rule)
Find all 4-connected components of non-zero cells. For each component, check if its bounding box is fully filled (component_size == bbox_area). Among those with fully-filled bboxes, pick the one with the most color-2 cells. Crop that bounding box from the input.

```python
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
- There are always exactly 3 connected components; only the "winner" has most color-2 cells
- All components happen to fill their bounding boxes in every example
- encode() returns (10,30,30), needs np.newaxis for batch dim

### What I tried
1. **ONNX model via onnx.helper + onnxruntime**: Built a ~120-node model with iterative MaxPool(3,3)×10 for CC labeling, component peeling, bbox computation, crop+pad. Kept hitting runtime errors:
   - Pad node: pads tensor must have exactly 8 elements for 4D (was giving 7 or 12)
   - Equal node on float inputs (opset 14 supports this)
   - Reverse op not in opset 10 (used Gather with reversed indices instead)
   - Input shape mismatch: model expected (1,10,30,30) but ORT complained about dims 2,3 being 10 vs 30 — the minimal Identity model with same input spec WORKS, suggesting a shape inference issue in the complex model
2. **Never got to compile_score**: Spent all turns debugging onnxruntime instead of using the proper compile_score/evaluate path

### Concrete next steps
1. **Use compile_score with spec JSON** — NOT raw onnx.helper + onnxruntime. Write spec JSON, call compile_score
2. OR **use evaluate()** from the preloaded scorer module: `evaluate(model_proto, TASK)` to test an onnx.ModelProto
3. The CC labeling approach via iterative MaxPool works conceptually (playbook confirms feasibility). Fix the Pad pads tensor to exactly 8 elements: `[0,0,0,0,0,0,pbi,pri]`
4. Alternative cheaper approach: Since grid is only 10x10 and blocks are always rectangular, could use CumSum 2D prefix sum to check rectangle fill efficiently, avoiding full CC labeling
5. Current solution costs 26278 using CumSum+MatMul. Any new solution must beat that.

### Similar solved tasks to study
- task049 (cost unlisted): Similar crop pattern using ReduceSum+ArgMax+MatMul for bbox
- task021 (cost unlisted): Downsample/crop with ReduceSum+ArgMax approach
- task174 (cost 32868): Compact blob detection with ReduceMax+ReduceMin+bbox+ArgMax+MatMul

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
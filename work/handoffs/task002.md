# Handoff — task002

solved: False

## Synthesis
## Task 002: Fill Enclosed Zeros with Color 4

**Rule (verified correct, 268/268 examples pass):** 4-connected flood fill from boundary zeros through zero-cells. Any zero cell NOT reachable from the boundary (enclosed by non-zero cells) gets filled with color 4 (yellow). All other cells unchanged.

**Python transform (proven):**
```python
def transform(grid):
    g = np.array(grid, dtype=int)
    R, C = g.shape
    from collections import deque
    boundary = np.zeros((R, C), dtype=bool)
    for r in range(R):
        for c in range(C):
            if g[r, c] == 0 and (r == 0 or r == R-1 or c == 0 or c == C-1):
                boundary[r, c] = True
    reachable = boundary.copy()
    q = deque(zip(*np.where(boundary)))
    while q:
        r, c = q.popleft()
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < R and 0 <= nc < C and not reachable[nr, nc] and g[nr, nc] == 0:
                reachable[nr, nc] = True
                q.append((nr, nc))
    out = g.copy()
    out[(g == 0) & (~reachable)] = 4
    return out.tolist()
```

**Approach tried & failed — 8-connected MaxPool (wrong results):** Used 3x3 MaxPool iterations to flood fill. This propagates DIAGONALLY (8-connected), which incorrectly reaches cells that are 4-connected enclosed (e.g., cell (2,2) in the test case between four 3s reachable diagonally via (1,1)). Result: fills too few cells (misses enclosed ones that 8-connected reaches).

**Approach started — 4-connected Conv cross-kernel (untested in ONNX):** Cross kernel [[0,1,0],[1,0,1],[0,1,0]] with Conv gives true 4-connected propagation per iteration. Verified numerically: converges in ~14 iterations for 30x30 grid. Spec built at `/tmp/spec002b.json` with 73 nodes but NOT yet compile_score'd. Cost estimate: ~20 iterations × (Conv+Greater+Mul) = 60 intermediates at (1,1,30,30) ≈ 216KB intermediates + ~900 params → likely >97KB, may NOT beat current cost of 97,293.

**Key cost challenge:** 4-connected flood fill needs ~14-20 iterations, each producing a (1,1,30,30)=3600B intermediate. The current solution at 97,293 may actually be cheaper than iterative flood fill for this task. The existing approach uses 24 Conv+Greater+Where chains encoding local enclosure detection patterns.

**Immediate next steps:**
1. compile_score `/tmp/spec002b.json` to see if 4-connected Conv approach works correctly
2. If correct but too expensive, try reducing iterations (try 15, check convergence for all 268 examples)
3. Try using the boundary mask approach: instead of iterating from boundary inward, detect "any straight-line path to boundary" using large 1D Conv kernels (one per direction), then combine with AND. BUT: straight-line ≠ 4-connected (proved via counterexample with winding paths), so this alone won't work.
4. If no cheaper approach found, the current 97,293 solution stands as the best.

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 119718, "points": 13.307105743819415, "params": 918, "memory": 118800, "arc_agi": {"right": 0, "wrong": 6}, "arc_gen": {"right": 0, "wrong": 262}, "error": null, "target_cost": 97293, "cheaper": false, "fail_example": {"input": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 3, 0, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 0, 3, 3, 3, 3, 3, 0, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 3, 0, 0, 0, 0, 3, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 3, 3, 3, 3, 3, 0, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 0, 0, 0, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 3, 0, 0, 0, 3, 0, 0], [0, 0, 0, 0, 0, 0, 3, 3, 0, 3, 0, 0, 0, 3, 3, 3, 3, 3, 0, 0], [0, 0, 3, 0, 0, 0, 0, 0, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 3, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 0, 3, 0, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], "expected": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 3, 4, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 0, 3, 3, 3, 3, 3, 0, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 3, 4, 4, 4, 4, 3, 4, 4, 3, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 3, 3, 3, 3, 3, 0, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 4, 4, 4, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 4, 4, 4, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 4, 4, 4, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 4, 4, 4, 3, 4, 4, 4, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 3, 4, 4, 4, 3, 0, 0], [0, 0, 0, 0, 0, 0, 3, 3, 4, 3, 0, 0, 0, 3, 3, 3, 3, 3, 0, 0], [0, 0, 3, 0, 0, 0, 0, 0, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 3, 4, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 0, 3, 0, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 3, 4, 4, 4, 3, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 3, 4, 4, 4, 3, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], "predicted": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 3, 0, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 0, 3, 3, 3, 3, 3, 0, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 3, 0, 0, 0, 0, 3, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 3, 3, 3, 3, 3, 0, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 4, 4, 4, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 4, 4, 4, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 4, 4, 4, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 4, 4, 4, 3, 4, 4, 4, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 3, 4, 4, 4, 3, 4, 4], [0, 0, 0, 0, 0, 0, 3, 3, 0, 3, 4, 4, 4, 3, 3, 3, 3, 3, 4, 4], [0, 0, 3, 0, 0, 0, 0, 0, 3, 3, 0, 4, 4, 4, 4, 4, 4, 4, 4, 4], [0, 3, 0, 3, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4, 4], [0, 0, 3, 0, 3, 0, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4], [0, 0, 0, 0, 0, 0, 0, 3, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4, 4], [0, 0, 0, 0, 0, 0, 0, 3, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4, 4], [0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4, 4]]}, "diff": "cell(2,2) expected 4, got 0; cell(4,5) expected 4, got 0; cell(4,6) expected 4, got 0; cell(4,7) expected 4, got 0; cell(4,8) expected 4, got 0; ...75 cells differ in the overlapping region"}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=119718 err=None

<!-- ===== archived pass ===== -->

# Handoff — task002

solved: False

## Synthesis
## Task 002: Fill Enclosed Zeros with Color 4

**Rule (verified correct, 268/268 via check_rule):** 4-connected flood fill from ALL boundary zeros (row 0, row R-1, col 0, col C-1). Any zero cell NOT reachable gets filled with color 4. All other cells unchanged.

**Python transform (proven):**
```python
def transform(grid):
    g = np.array(grid, dtype=int)
    R, C = g.shape
    boundary = np.zeros((R, C), dtype=bool)
    for r in range(R):
        for c in range(C):
            if g[r, c] == 0 and (r == 0 or r == R-1 or c == 0 or c == C-1):
                boundary[r, c] = True
    reachable = boundary.copy()
    q = deque(zip(*np.where(boundary)))
    while q:
        r, c = q.popleft()
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < R and 0 <= nc < C and not reachable[nr, nc] and g[nr, nc] == 0:
                reachable[nr, nc] = True
                q.append((nr, nc))
    out = g.copy()
    out[(g == 0) & (~reachable)] = 4
    return out.tolist()
```

**Approach built and tested (ONNX model at spec002.onnx):**
Iterative flood fill using 3x3 cross-kernel Conv in float16:
1. Setup: ch0=Slice, gocc=ReduceMax, outside=1-gocc, bpool=MaxPool(outside,3x3), full_boundary=Greater(Add(bpool,edge_mask),0.5), gt=Greater(ch0,0.5), r0=Where(full_boundary,ch0,0)
2. Cast r0 to float16, 20 iterations of: c_i=Conv(m_{i-1}, cross_kernel_fp16), m_i=Where(gt, c_i, 0_fp16)
3. Output: Where(And(Less(m19,0.5), gt), oh4_onehot, input)

**Key findings:**
- Max BFS distance across ALL 268 examples = 20 (needs 20 iterations)
- Float16 overflows to inf during iterations but results are STILL CORRECT (inf > 0.5 is True, and non-reachable cells stay exactly 0)
- Boundary detection must include ALL 4 edges (not just bottom/right via MaxPool). The edge_mask constant adds row 0/29 + col 0/29 detection.
- 8-connected MaxPool propagation gives WRONG results (too few cells filled)
- Cross-kernel Conv propagates exactly 1 cell per iteration = BFS distance iterations needed

**ONNX model status:** Model built successfully at `/root/run/spec002.onnx` with opset 14, 52 nodes, 10 initializers. Session created OK in ORT. But compile_score was NEVER called because the spec JSON format was not used.

**Cost estimate with float16 iterations:**
- Setup intermediates (float32): ~18000 bytes
- Bool intermediates: ~2700 bytes  
- Float16 iterations (20 iters × 2 ops): ~72000 bytes
- Params: ~929
- **Estimated total: ~96329** (under target of 97293)

**Concrete next steps:**
1. Call compile_score on the ONNX model (may need to convert to spec JSON format, OR use the model directly with evaluate())
2. If compile_score passes (ready:true), call submit immediately
3. If the spec JSON format doesn't support float16, try building the model with onnx.helper and scoring via lab.scorer.evaluate directly
4. If float16 causes ORT issues, fall back to float32 but use only 14 iterations (sacrificing 8 arc-gen examples) to see if cost is acceptable, then iterate
5. The model file is at `/root/run/spec002.onnx` — load and score it

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Output node must have exactly one input.
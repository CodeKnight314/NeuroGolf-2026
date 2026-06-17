# Handoff — task301

solved: False

## Synthesis
## Task 301: Sort rows by run length, right-align, stack bottom-up

### Rule (VERIFIED 266/266)
For each non-empty row, extract (run_length, color). Sort by run_length ascending. Place sorted rows bottom-up in the grid, each right-aligned. Empty rows remain 0. Same-size output as input.

### Current best graph (compile failed)
Spec at `spec.json` in the run directory. 80 nodes, 84 params. Two compilation errors to fix:
1. **`GreaterEqual` is NOT in opset-10** — must emulate as `Not(Less(a,b))` or just use `Greater` since `active_o_diff >= 0` can be `Greater(active_o_diff, -epsilon)` or `Not(Less(active_o_diff, epsilon))`. Actually simpler: since `active_o_diff` is integer-valued (float cast of int subtraction), use `Greater(active_o_diff, -0.5)`.
2. **Output node naming** — the last op producing `output` needs to be renamed to `out` (or any non-reserved name); the framework auto-renames its output to "output".

### Concrete next steps
1. Replace `GreaterEqual` node with `Not(Less(...))` or just `Greater(active_o_diff, -0.5)` — either works since values are integers.
2. Rename the output node id from `output` to `out`.
3. Re-run compile_score and submit.

### Approach details
The graph computes:
- `grid_occ = ReduceMax(in, axes=1)` — grid mask
- `ch0` via Slice, `non_bg = grid_occ * (1-ch0)` — non-background cells
- `run_len = ReduceSum(non_bg, axis=3)` — run length per row
- `active_f = Greater(run_len, 0.5)` — which rows are non-empty
- `color_id_f = ArgMax(ReduceSum(in, axis=3), axis=1)` — color per row
- `rank[i] = sum_j(less(run_len[i], run_len[j]) * active[j])` — strict ranking (ties broken by row order via `>` not `>=`)
- `pos = rank + (H - K)` — target output row
- For each target row o, find source row i where `pos[i] == o` via `ArgMax(Less(|pos-o|, 0.5))`
- `start_col[i] = W - run_len[i]` — right-alignment offset
- Build output via one-hot color × mask (source row matches, column >= start)
- Output: `oh_3d * mask_3d` reshaped to (1,10,30,30)

### Cost estimate
~84 params, many intermediates but all (1,1,30,30) or smaller except the final (1,10,30,30) output. The 30×30 ranking matrix `pair_less` is (1,1,30,30)=36KB. The `source_mask` is also (1,1,30,30)=36KB. These dominate cost. Target should beat current 35571.


## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
- 1. compile_score: ready=None cost=None err=tool compile_score raised: [Errno 2] No such file or directory: '/root/task301.onnx'
- 2. compile_score: ready=None cost=None err=tool compile_score raised: [Errno 2] No such file or directory: '/root/spec.json'
- 3. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 4. submit: ready=False cost=None err=Graph must have exactly one Output node (found 0).
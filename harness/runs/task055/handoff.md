# Handoff — task055

solved: False

## Synthesis
<tool_call>
<function=write_handparameter name="summary">## Task 055 - Fill Regions Between 8-Lines

### Rule (VERIFIED CORRECT - 265/265 examples pass check_rule)
The grid contains horizontal and vertical lines of color 8 (teal) that span the full width/height. These divide the grid into a 3×3 band pattern. Each interior region is filled with a fixed color based on (row_band, col_band):

| | Col band 0 (left) | Col band 1 (center) | Col band 2 (right) |
|---|---|---|---|
| Row band 0 (top) | 0 (keep) | **2** | 0 (keep) |
| Row band 1 (mid) | **4** | **6** | **3** |
| Row band 2 (bot) | 0 (keep) | **1** | 0 (keep) |

8-line cells stay as 8. Corner regions stay 0. Padding stays 0.

### What I built (not yet compiled successfully)
Verified numpy `def transform(grid)` passes all 265 examples. Attempted ONNX graph using:
- Slice channel 8, ReduceMax for grid mask, Where for masked_ch8
- ReduceMin to detect all-8 rows/cols
- **MatMul with precomputed lower-triangular matrix (30×30, 900 params)** for exclusive cumulative sum → band index
- Equal checks (Abs diff < 0.5) for band==0,1,2
- And for (row_band, col_band) color masks
- Cast bool→float, Sum for fill_sum, Clip for ch0
- Concat all 10 channels

### Build failures
1. Node id 'output' is reserved — need to name final op node something else (e.g. "concat_out"), and NOT have a separate "output" kind=output node — the last op's output is auto-named.
2. CumSum not in opset-10 — replaced with MatMul(lower_triangular, col_sums) approach.
3. "Input" op not valid — need `{"kind": "input"}` node.

### Concrete next steps
1. Fix the spec: rename concat node to e.g. "concat_out", remove the "output" kind=output node entirely (the spec compiler auto-makes the last node's output the graph output).
2. If that doesn't work, build via onnx.helper in run_python with opset 11 (CumSum is legal there per session intel), export to ONNX, then score via `lab.scorer.evaluate`.
3. The MatMul approach adds 1800 params (two 30×30 matrices). A cheaper alternative: detect band counts differently. Or use opset 11 with CumSum to save those params.
4. The numpy transform for check_rule is proven correct — translate it faithfully into the graph.
</parameter>
<parameter=summary>## Task 055 - Fill Regions Between 8-Lines

### Rule (VERIFIED CORRECT - 265/265 examples pass check_rule)
The grid contains horizontal and vertical lines of color 8 (teal) that span the full width/height. These divide the grid into a 3×3 band pattern. Each interior region is filled with a fixed color based on (row_band, col_band):

| | Col band 0 (left) | Col band 1 (center) | Col band 2 (right) |
|---|---|---|---|
| Row band 0 (top) | 0 (keep) | **2** | 0 (keep) |
| Row band 1 (mid) | **4** | **6** | **3** |
| Row band 2 (bot) | 0 (keep) | **1** | 0 (keep) |

8-line cells stay as 8. Corner regions stay 0. Padding stays 0.

### What I built (not yet compiled successfully)
Verified numpy `def transform(grid)` passes all 265 examples. Attempted ONNX graph using:
- Slice channel 8, ReduceMax for grid mask, Where for masked_ch8
- ReduceMin to detect all-8 rows/cols
- **MatMul with precomputed lower-triangular matrix (30×30, 900 params)** for exclusive cumulative sum → band index
- Equal checks (Abs diff < 0.5) for band==0,1,2
- And for (row_band, col_band) color masks
- Cast bool→float, Sum for fill_sum, Clip for ch0
- Concat all 10 channels

### Build failures
1. Node id 'output' is reserved — need to name final op node something else (e.g. "concat_out"), and NOT have a separate "output" kind=output node — the last op's output is auto-named.
2. CumSum not in opset-10 — replaced with MatMul(lower_triangular, col_sums) approach.
3. "Input" op not valid — need `{"kind": "input"}` node.

### Concrete next steps
1. Fix the spec: rename concat node to e.g. "concat_out", remove the "output" kind=output node entirely (the spec compiler auto-makes the last node's output the graph output).
2. If that doesn't work, build via onnx.helper in run_python with opset 11 (CumSum is legal there per session intel), export to ONNX, then score via `lab.scorer.evaluate`.
3. The MatMul approach adds 1800 params (two 30×30 matrices). A cheaper alternative: detect band counts differently. Or use opset 11 with CumSum to save those params.
4. The numpy transform for check_rule is proven correct — translate it faithfully into the graph.</parameter>
</function>
</tool_call>

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
- 2. compile_score: ready=False cost=None err=Graph must have exactly one Input node (found 0).
- 3. compile_score: ready=False cost=None err=Graph must have exactly one Output node (found 0).
- 4. compile_score: ready=False cost=None err=Node id 'output' is reserved.
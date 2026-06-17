# Handoff — task374

solved: False

## Synthesis
## Task 374: Recolor 3 bars of color-5 by length rank

### Rule (VERIFIED: 267/267 all_match)
All cells are color 5 forming exactly 3 connected components (bars), always straight lines (horizontal or vertical). Rank bars by length (number of cells): longest→color 1, middle→color 4, shortest→color 2.

### Correct solution exists at cost 66132 (spec374.json)
Built with: Slice ch5 → Conv 3×3 neighbor detect → Sign+Mul → is_v/is_h → ReduceSum per col/row → rank by ReduceMax/Min → Less(Abs(Sub)) comparison → Mul+Add channel assembly → Concat 10 channels. 52 nodes, 18 full-grid (1,1,30,30) intermediates = 65192 bytes memory + 940 params.

### Why it's too expensive (target: 13041)
The bottleneck is 18 full-grid intermediates at 3600 bytes each. The target needs ~3-4 full-grid intermediates.

### Key attempted approaches and outcomes
1. **Simple col_sum/row_sum without Conv**: bar_len = max(col_sum[c], row_sum[r]) fails (107/267 wrong) because bars can share columns/rows, inflating sums by 1-2. col+row-1 and col*row also fail.
2. **Overlap correction without Conv**: tried approximating overlap via row_sum>=2 filtering. Fails because the classification of which cells are vertical vs horizontal still needs Conv (neighbor detection).
3. **golf_search**: only found CSE savings (60 bytes).

### Critical insight not fully exploited
The current solution (cost 13041) uses "8x MaxPool + ScatterND + Gather + ReduceMax/ReduceMin + Where" suggesting it works primarily with 1-D projections (col_sum/row_sum as (1,1,1,30)/(1,1,30,1) tensors ≈120 bytes each) rather than full-grid intermediates. The 8 MaxPool ops likely run on small 1-D tensors, not the mask. Only 3-4 full-grid intermediates needed.

### Concrete next steps
1. **Avoid full-grid is_v/is_h entirely**. Compute col_sum=ReduceSum(mask,[2]) and row_sum=ReduceSum(mask,[3]) as 1-D tensors. Use MaxPool on these 1-D tensors with different kernel sizes to detect bar heights. The overlap issue can potentially be handled by noting that inflated col_sum values (L+k where k∈{1,2}) still uniquely identify bars when combined with the observation that bars sharing a column have very different lengths.
2. **Try Gather-based routing**: compute bar heights as scalars, use Gather/Where to assign per-cell colors from 1-D lookups, broadcast back to grid.
3. **Consider**: a single (3,1,k,k) ConvTranspose or large-kernel Conv that directly produces the 3 output channels, if the nonlinearity can be handled by the bias term.
4. **The overlap inflation is at most +2** per bar. If bar lengths differ by ≥3, the simple max(col,row) approach works. Only tie-breaking for close lengths needs the Conv. A hybrid: use max(col,row) for most cells, and only apply Conv-based correction where lengths are close (within 2).

## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 66132, "points": 13.900591976328764, "params": 940, "memory": 65192, "arc_agi": {"right": 5, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 13041, "cheaper": false, "note": "correct but NOT cheaper than the current 13041 (yours 66132). In optimize mode a solution is only accepted if cost < 13041. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Output node must have exactly one input.
- 2. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 1 : FAIL : Node (output) Op (Concat) [ShapeInferenceError] All inputs to Concat must have same rank
- 3. compile_score: ready=True cost=66132 err=None
- 4. submit: ready=True cost=66132 err=None
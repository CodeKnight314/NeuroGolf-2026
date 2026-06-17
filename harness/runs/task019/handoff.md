# Handoff — task019

solved: False

## Synthesis
## Task 019 — Scale/Tile with 8s

### VERIFIED RULE (check_rule: 267/267 all_match)
1. Tile input 2x2 (nearest neighbor upscale)
2. For each zero cell in the tiled output, place color 8 if ANY of its 4 diagonal neighbors has a nonzero value

Equivalently: convolve the tiled scalar grid with kernel [[1,0,1],[0,-4,0],[1,0,1]], place 8 where source==0 AND conv>=1. OR equivalently: extract ch0 (background) of tiled one-hot, compute `not_bg = 1 - ch0`, convolve not_bg with [[1,0,1],[0,0,0],[1,0,1]], place 8 where ch0==1 AND diag_sum > 0.

### What was verified
- `check_rule` returned `{right:267, wrong:0, total:267, all_match:true}` on train+test+arc-gen
- Test function in numpy confirmed on all 267 examples

### What I tried for the graph spec
- Built an onnx graph with onnx.helper using: ConvTranspose(stride=2,group=10) for tiling → Slice to 30x30 → extract ch0 → Sub for not_bg → Conv with diagonal kernel → Greater for mask → And for 8_mask → Mul/Add for output
- Hit a TypeError on Slice node construction (numpy_init passed as node input instead of initializer name string)
- Did NOT get to compile_score before budget expired

### Concrete next steps (very close to done)
1. Fix the Slice node: use initializer NAME strings not numpy_helper objects as node inputs
2. Alternatively, build the graph via the JSON spec format (simpler, no onnx.helper issues):
   - `"kind":"input"`, ConvTranspose tile 2x2, Slice crop, extract ch0 via channel Slice, Sub(1,ch0), Conv diagonal, Greater threshold, And for mask, Cast→Mul/Add for output
3. Or use a simpler approach: compute scalar_grid = ReduceSum(input * [0..9] weights), ConvTranspose tile scalar, Conv diagonal on scalar, threshold, Where to place 8 on the tiled one-hot
4. `compile_score` the spec, then `submit`

### Key construction details for the graph
- ConvTranspose: weight (10,1,2,2) all=1, group=10, stride=2, kernel_shape=[2,2] — tiles one-hot 2x2
- Slice: crop (1,10,30,30) from ConvTranspose output
- ch0 extraction: Slice on channel dim [0:1]
- Diagonal kernel: [[1,0,1],[0,0,0],[1,0,1]] — sums diagonal neighbors' not_bg
- Output: tiled*(1-mask8) + 8_onehot*mask8 where mask8 = (ch0>0.5) AND (diag_sum>0.5)

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
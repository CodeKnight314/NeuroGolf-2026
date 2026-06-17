# Handoff — task169

solved: False

## Synthesis

## Task 169 - Synthesis

### Rule (VERIFIED CORRECT via check_rule on all 266 examples):
Find all contiguous components of color 5 (4-connectivity), and recolor each by its size:
- size 4 → color 1
- size 3 → color 2
- size 2 → color 3

Formula: `color = 5 - component_size`. Max component size = 4, max components = 6.

### What was tried:
1. **Iterative MaxPool CC labeling** (playbook pattern): Slice ch5 → Greater(mask,0) → Where(mask, -arange(900), -999) → 5 rounds MaxPool(doubling kernels 3,5,9,17,33)+Where → Neg → Cast int64 → ScatterND histogram(opset18) → Gather sizes → Sub(5, sizes) → one-hot output. 

2. **Encountered and fixed multiple ONNX errors:**
   - Where shape mismatch (arange was 1D, needed (1,1,30,30)) ✓ fixed
   - MaxPool strides attribute size (needs [1,1] not [1]) ✓ fixed  
   - ScatterND `reduction="add"` attribute not recognized (needs opset 16+, tried opset 18) ✓ fixed
   - **ACTUAL GRIDS ARE 10x10, not 30x30** — the encode() function pads to 30x30, but the ONNX input tensor IS (1,10,30,30). The graph needs to work on the full 30x30 tensor but only the top-left 10x10 has data. Arange900 = -np.arange(900).reshape(1,1,30,30) is correct for the 30x30 grid.

### The actual bug remaining:
The code was crashing on `Task['train'][0]['input']` being shape (10,10) when I tried to reshape to (1,10,30,30) WITHOUT using `encode()`. The encode() function handles the padding. In the ONNX graph, input is already (1,10,30,30) one-hot, so the graph itself is correct.

### Next steps:
1. Write the spec JSON (not raw ONNX) using the compile_score/spec path. The spec format uses `"kind":"input"` for input, `"kind":"constant"` for weights, and `"kind":"op"` for operations.
2. The opset needs to be >=16 (or 18) for ScatterND with reduction="add", OR use opset 14 and replace ScatterND with a different counting approach (e.g., for each of the 900 possible label positions, use Equal+ReduceSum — but that's expensive; better: use MatMul with a one-hot-encoded label matrix).
3. **Key insight**: The encode function already produces (1,10,30,30). Grids are 10x10 placed top-left. The arange should be (1,1,30,30) covering all 900 positions. MaxPool kernels up to 33x33 cover the full 30x30 grid.
4. **Alternative to ScatterND**: After getting positive integer labels L (1,1,30,30), flatten to (900,), then use MatMul: create a (900, 900) one-hot matrix from L, multiply by ones(900,1) to get histogram (900,), then Gather. Or simpler: since max label value ≤ 899, use a (1,900)→(1,900) approach.
5. **Simplest counting without ScatterND**: For each of the 900 possible label indices j, compute `(L == j)` mask and sum. But 900 iterations is too many. Instead: use the fact that max component count is 6 and sizes ≤ 4. Could enumerate the unique labels by sorting.

**Recommended fix**: Build the spec JSON properly and use compile_score. Make sure to use encode() or manual padding to get the right (1,10,30,30) shape. For ScatterND, try opset 18 or replace with a MatMul-based histogram.


## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
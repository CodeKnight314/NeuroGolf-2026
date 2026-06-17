# Handoff — task072

solved: False

## Synthesis
# Task 072 — Handoff

## Rule (VERIFIED CORRECT on all 268 examples)
Input is a 13×5 grid with a yellow (color 4) divider row at row 6. Top half = rows 0-5, bottom half = rows 7-12. Output is 6×5: color 3 where top and bottom cells differ (across ALL channels), color 0 where they match. XOR between the two halves.

```python
def transform(grid):
    g = np.array(grid)
    # Find divider row (all 4s)
    for r in range(g.shape[0]):
        if np.all(g[r] == 4):
            d = r; break
    n = d  # always 6
    out = np.zeros((n, g.shape[1]), dtype=int)
    out[g[:d] != g[d+1:d+1+d]] = 3
    return out.tolist()
```

**Key simplification verified:** Since all non-zero cells use color 2 (one-hot channel 2=1), comparing ONLY channel-0 (background=1 where cell is empty) gives identical XOR results. So `top_ch0 != bot_ch0` ≡ `top != bot`.

## Current solution: cost 1309 (NOT CHEAPER — this is the target to beat)

## My best approach: cost 1876 (correct, but NOT cheaper)
- Slice channel 0 of top half and bottom half: two (1,1,6,5) tensors
- Sub + Abs = XOR mask (1,1,6,5)
- Sub(1, mask) = bg for channel 0
- Concat([bg, 0,0, xor, 0,0,0,0,0,0]) → (1,10,6,5)
- Pad to (1,10,30,30) as output

## Approaches tried and failed
1. **Conv to expand 1→10 channels** (no fp16): Cost 1716. Correct but still >1309. The (1,10,6,5) Conv output = 1200 bytes intermediate dominates.
2. **Pad then Conv on full 30×30**: WRONG — Conv bias adds 0.5 to channel 0 everywhere including padding, so padding area shows as color 0 (not empty), causing size mismatch.
3. **fp16 via spec JSON**: Failed — spec JSON doesn't support FLOAT16 dtype in constants ("Constant 'cw' has unknown dtype 'FLOAT16'").
4. **fp16 via onnx.helper**: Built model with Cast→fp16 before Conv and fp16 weights. Pad op failed with opset-10 (Pad:2 takes 1 input, not 2 with pads as input). Need opset-11+ for Pad with dynamic pads, OR use Pad-10 with pads as ATTRIBUTE not input.

## Concrete next steps for the winning approach
**The fp16 via onnx.helper approach is the most promising path to beat 1309:**

1. Fix the Pad op: In opset-10, Pad has signature `Pad(X)` with `pads`, `value`, `mode` as **attributes** (not inputs). The previous code passed `pads` as an input (Pad:2 signature) which is opset-11+. Use `helper.make_node("Pad", ["conv_out"], ["output"], pads=[0,0,0,0,0,0,24,25], mode="constant", value=0.0)`.

2. The model structure should be:
   - Slice×2 (fp32, small) → Sub → Abs → Cast(fp16) → Conv(fp16, weights+bias in fp16) → Pad(fp16 with attribute pads) → output (auto-cast to fp32)
   
3. Expected cost with fp16: memory ≈ 120×4(fp32 slices+sub+abs) + 60(fp16 cast) + 600(fp16 conv output) = 540 bytes; params ≈ 16(int64) + 40(fp16 weights) = 56; **total ≈ 596** — well under 1309!

4. Key gotcha: Pad in opset-10 takes pads as ATTRIBUTE, not input. The "pads" should be a node attribute list, not a tensor input.

5. After building the .onnx file, use `lab.scorer.evaluate(model_path)` or the compile_score flow to verify correctness.

6. If fp16 doesn't work for some runtime reason, the Conv approach without fp16 costs 1716 — still the cheapest non-fp16 option. Try eliminating one small intermediate (e.g., fuse Sub+Abs if possible, or find a way to avoid the inv_mask/Conv bias workaround).


## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 1884, "points": 17.45884754486369, "params": 84, "memory": 1800, "arc_agi": {"right": 6, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 1309, "cheaper": false, "note": "correct but NOT cheaper than the current 1309 (yours 1884). In optimize mode a solution is only accepted if cost < 1309. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=True cost=1884 err=None
- 2. compile_score: ready=False cost=None err=onnxruntime.capi.onnxruntime_pybind11_state.Fail: [ONNXRuntimeError] : 1 : FAIL : Non-zero status code returned while running Conv node. Name:'output' Status Message: Input channels C is not equal to kernel channels * group. C: 25 kernel channels: 1 group: 1
- 3. compile_score: ready=False cost=36516 err=onnxruntime.capi.onnxruntime_pybind11_state.Fail: [ONNXRuntimeError] : 1 : FAIL : Non-zero status code returned while running Conv node. Name:'output' Status Message: Input channels C is not equal to kernel channels * group. C: 10 kernel channels: 1 group: 1
- 4. compile_score: ready=False cost=4116 err=None
- 5. compile_score: ready=True cost=1876 err=None
- 6. compile_score: ready=False cost=None err=Constant 'cw' has unknown dtype 'FLOAT16'.
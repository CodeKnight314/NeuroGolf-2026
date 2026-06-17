# Handoff — task333

solved: False

## Synthesis

## Task 333: Rule

The task has a single 2×2 block (always color 3 in all examples) somewhere on the grid. Each isolated non-block pixel (any color except 0 and 3) "shoots a ray" toward the block, filling cells between it and the block with its color:
- If the pixel is in the block's row range (rows br1..br2), it fills horizontally toward the block (left or right)
- If the pixel is in the block's column range (cols bc1..bc2), it fills vertically toward the block (up or down)
- The fill does NOT overwrite the 2×2 block itself
- Background (ch0) is suppressed where fills land

Verified: `check_rule` passed ALL 265 examples (train+test+arc-gen).

## Working Solution (cost 1,413,352 — too high, target 24,585)

Built with `onnx.helper` at opset 14. Uses 8 CumSum passes (4 forward, 4 reversed via Gather) on (1,10,30,30) tensors for per-channel fill propagation. The graph is correct (evaluate returns ready=True) but has ~39 full-size (1,10,30,30)=36KB intermediates.

Saved: `/tmp/model333_final.onnx`

## Why It's Too Expensive

The core issue: every per-channel CumSum produces a (1,10,30,30)=36,000 byte intermediate. With 8 CumSums + surrounding Mul/Greater/Cast ops, total intermediate memory is ~1.4M bytes. Target is <24,585 bytes total (params+memory).

## The Cost Barrier

The current solution at 24,585 has ZERO (1,10,30,30) intermediates. All intermediates are (1,1,30,30)=3,600 bytes or smaller. The last op must produce (1,10,30,30) output with 0 memory.

## Approaches Tried and Why They Failed

1. **Per-channel CumSum on (1,10,30,30)**: Correct but 36KB per intermediate. Way over budget.
2. **Occupancy-based CumSum + per-channel has_source**: Need (1,10,30,30) for the Mul(cumsum_mask, has_source) broadcast. Over budget.
3. **MaxPool for CumMax propagation**: Same problem — operates on (1,10,30,30) input.
4. **Concat of 10 (1,1,30,30) channels**: 10×3600 = 36,000 bytes just for the Concat inputs. Over budget.
5. **Color-index approach (ArgMax → propagate index → one-hot via Gather)**: The one-hot conversion (Gather on 10×10 identity) creates a (1,1,30,30,10)=36,000 byte intermediate.

## What Would Work (Next Steps)

The solution needs to avoid ALL (1,10,30,30) intermediates. Possible approaches:

1. **Single Conv as last op**: Conv(small_input(1,C,30,30), W(10,C,K,K)) → output. If C=1 and the single channel encodes the fill pattern (e.g., color index * fill_indicator), a carefully designed Conv kernel could decode it. Challenge: Conv is linear and can't do thresholding, but the input might already be binary/integer-valued.

2. **MatMul-based construction**: MatMul can route (1,1,30,30) masks into (1,10,30,30) output if the color information is encoded in a matrix. E.g., construct a (900,10) matrix from the fill pattern and multiply.

3. **Spec JSON approach with compile_score**: The spec compiler might handle intermediates differently than raw onnx.helper. Try building via spec JSON nodes and using `compile_score` / `golf_search` to mechanically optimize.

4. **The key observation**: For one-hot encoding, fill_ch_k = fill_spatial_mask * has_source_k. The spatial mask is (1,1,30,30), has_source_k is a scalar per channel per direction. If the final op is `output = input + spatial_mask * channel_selector` where channel_selector is (1,10,1,1), the broadcast gives (1,10,30,30) directly. But channel_selector must correctly encode which channels fill in each direction — this may need per-direction (1,10,1,1) tensors composed into one.


## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
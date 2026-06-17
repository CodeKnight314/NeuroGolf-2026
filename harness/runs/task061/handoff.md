# Handoff — task061

solved: False

## Synthesis

# Task 061 — Handoff

## Rule (VERIFIED 267/267)
`output[r,c] = ((r * c) % period) + 1` where `period = max color value in input grid`.
Cells outside the input grid must be all-zero across all channels.

## Current solution: cost 17928 (not beatable yet)
Uses: ReduceMax, Mul, Mod, Equal, Cast — 5 ops. Must be built with onnx.helper + opset 13+ (Mod is opset 13).

## What I tried
1. **Spec JSON path (opset-10)**: Built mod via Div+Cast+Mul+Sub chain. Correct on all examples BUT output is full 30×30 with non-zero values in padding area → grader reports "size mismatch: expected 18x18, got 30x30". Cost 57705. Added Where(mask_bool, expected, -1) to mask padding → fixed correctness (ready:true, all 267 pass) but cost still 57705.

2. **onnx.helper + opset 14 with Mod**: Built graph directly, Mod replaces 4-op chain. ONNX model saved successfully but I couldn't run the quick verification due to a shape mismatch in the test (encode() returned 3D not 4D — likely need `.reshape(1,10,30,30)` on the encode result).

## Key cost problem
The (1,10,30,30) Equal→Cast chain + masking intermediates dominate. The current 17928 solution somehow avoids this.

## Concrete next steps
1. **Build with onnx.helper + opset 13/14**: Use Mod op directly. The encode() output needs reshaping to (1,10,30,30) for onnxruntime testing. Structure:
   - ArgMax(axis=1) → color per cell
   - ReduceMax → period (scalar)
   - Mod(rc_table, period) → mod values (1,1,30,30)
   - Add 1 → expected
   - Where(grid_mask_bool, expected, -1) → masked
   - Cast(INT64) → Equal(ch_idx INT64) → Cast(FLOAT) → output

2. **Key optimization to reach 17928**: The current solution likely avoids the Where/masking entirely by using a smarter trick. Possible approaches:
   - Precompute rc mod p tables for p=1..9 as constant (9×30×30=8100 params), Gather by period → eliminates Div/Cast chain
   - Use float16 intermediates to halve memory costs
   - Make the Equal output the final node (memory 0) by integrating mask INTO the expected value
   - Consider that the output ONE-HOT can be computed channel-by-channel and Concat'd, using per-channel (1,1,30,30) intermediates instead of (1,10,30,30)

3. **Submit path**: Must use onnx.helper (spec JSON doesn't support Mod). Save .onnx, pass path to compile_score/submit. For onnxruntime verification, encode input needs `.reshape(1,10,30,30)`.


## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 57705, "points": 14.036900896145495, "params": 913, "memory": 56792, "arc_agi": {"right": 5, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 17928, "cheaper": false, "note": "correct but NOT cheaper than the current 17928 (yours 57705). In optimize mode a solution is only accepted if cost < 17928. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=49603 err=None
- 2. compile_score: ready=True cost=57705 err=None
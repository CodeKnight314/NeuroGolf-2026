# Handoff — task061

solved: False

## Synthesis
TASK 061 - Rule: output[r,c] = ((r*c) % period) + 1, where period = max color value in input grid. Verified 267/267 (all train+test+arc-gen).

ENCODING: input is one-hot (1,10,30,30), color c → channel c, grid top-left, padding zeros outside.

NEEDS: opset 14 (for float Equal, Mod, Floor ops - confirmed legal on live grader per playbook).

WHAT WORKS: A graph built via onnx.helper with opset 14 that:
1. Detects period via ArgMax(input, axis=1) → ReduceMax → scalar
2. Computes Mod(precomputed_rc_table, period) → expected values
3. Adds 1, multiplies by grid mask, converts to int, Equal with channel indices
4. This passes evaluate() on train+test (verified in earlier calls: {'ready': True, 'arc_agi': {'right': 2, 'wrong': 0}} on 2 train examples)

WHAT FAILED:
- spec JSON path (compile_score): Mod op not available in opset-10 allowed ops. Must use onnx.helper with opset 14.
- Masking approach via Mul with ReduceMax-over-channels mask: produces correct 30x30 output but compile_score's grader reports "size mismatch: expected 18x18, got 30x30" — likely the output needs to be submitted via submit() with the onnx.helper model, not the spec JSON path.
- Cost was ~88K, far above 17928 target. Main cost drivers: many (1,1,30,30) float intermediates (3600 bytes each) and ArgMax int64 intermediate (7200 bytes).

CURRENT SOLUTION (cost 17928) uses: ReduceMax, Mul, Mod, Equal, Cast — only 5 ops. It likely precomputes r*c as an initializer, finds period via weighted ReduceMax, does Mod, and Equal with channel indices, with the Equal output being the final node (0 memory).

NEXT STEPS:
1. Build the model via onnx.helper (opset 14, ir_version 10) with input named 'input' and output named 'output'.
2. Key structure: precompute rc=(r*c) as (1,1,30,30) initializer (~3600 params); detect period as scalar via ReduceMax(input*ch_weights) over all axes; Mod(rc, period); Add 1; multiply by grid mask to zero outside; Equal with channel indices → output.
3. The mask multiplication to zero outside-grid cells is essential. Use ReduceMax(input, axis=1, keepdims=0) → (1,30,30) as grid mask.
4. For Equal: use float Equal (opset 14) to avoid Cast intermediates. Set expected to non-integer (e.g., 0.5) outside grid so it won't match any integer channel index.
5. Minimize cost: make Equal the final output node (0 memory); use float16 intermediates where possible; precompute rc as single initializer.
6. Submit via submit() with spec_path pointing to the onnx model, or rebuild as spec JSON if opset-10 compatible ops suffice (use Div+Floor+Mul+Sub to emulate Mod).

## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 110725, "points": 13.385195071208601, "params": 921, "memory": 109804, "arc_agi": {"right": 5, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 17928, "cheaper": false, "note": "correct but NOT cheaper than the current 17928 (yours 110725). In optimize mode a solution is only accepted if cost < 17928. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node 'mod' uses unknown op 'Mod'.
- 2. compile_score: ready=False cost=35115 err=None
- 3. compile_score: ready=False cost=71125 err=None
- 4. compile_score: ready=True cost=110725 err=None
- 5. compile_score: ready=False cost=None err=Constant 'ch_w' expects 10 value(s) for dims [1, 10, 1, 1], got 1.
- 6. compile_score: ready=False cost=85525 err=None
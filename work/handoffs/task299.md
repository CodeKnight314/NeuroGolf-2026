# Handoff — task299

solved: False

## Synthesis
## Task 299: Cross pattern fill

**Rule (verified 21/21 via check_rule):** Find all rows containing red (2) and all columns containing azure (8). Fill empty cells in red-only rows with 2, empty cells in azure-only columns with 8, and intersection cells (both red row AND azure column) with yellow (4). Preserve original colored cells. Background cells in rows/columns without red/azure stay 0.

**Correct spec built:** spec3.json — ReduceMax to detect row/col presence, Slice for channel extraction, Greater/Not/And for 4 boolean masks (ch0, ch2, ch4, ch8), Concat with reusable zero constant → (1,10,30,30) output. Cost: 16637 (params 917, memory 15720). compile_score: ready=true, 21/21 correct. NOT accepted because cost > 1706 target.

**Why it's expensive:** Dominated by (1,1,30,30) boolean mask intermediates (4×900=3600 bytes for And outputs), (1,10,30,1)/(1,10,1,30) ReduceMax intermediates (2400 bytes), and the Concat output (9000 bytes bool).

**Key optimization opportunity:** The task is SEPARABLE — output[k,r,c] = row_vec[k,r] × col_vec[k,c] where row_vec and col_vec encode which row-class and column-class each cell belongs to. The Mul(row_vec(1,10,30,1), col_vec(1,10,1,30)) → output approach makes the output node memory-free. But building row_vec and col_vec via Conv(channel-mix) costs 1200 bytes each, total intermediates ~4000-5000 bytes, still far above the 789-byte memory budget (1706-917 params).

**The 1706-cost solution** (from "blend-biohack44") uses [ReduceMax, And, Or, Not, Cast] — the dossier says to "preserve this construction." I could NOT reverse-engineer how it achieves only 789 bytes of memory. It must avoid ALL (1,1,30,30) intermediates entirely. Possible: using only (1,1,30,1) and (1,1,1,30) tensors and somehow assembling (1,10,30,30) in the final op without intermediate 30×30 tensors. I could not figure out how ReduceMax/And/Or/Not/Cast alone produce (1,10,30,30) from such small tensors — likely needs a Conv or MatMul step I couldn't identify.

**Concrete next steps:** (1) Examine the existing 1706-spec build script directly if accessible. (2) Try the separable Mul approach but replace Conv channel-mixing with a cheaper MatMul or Tile+Mul construction for row_vec/col_vec. (3) Explore whether Cast(bool→float) on small tensors followed by Conv(1x1 kernel) can assemble the 10-channel output cheaply. (4) Consider fp16 intermediates to halve memory costs.

## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 26837, "points": 14.802463188633931, "params": 917, "memory": 25920, "arc_agi": {"right": 3, "wrong": 0}, "arc_gen": {"right": 18, "wrong": 0}, "error": null, "target_cost": 1706, "cheaper": false, "note": "correct but NOT cheaper than the current 1706 (yours 26837). In optimize mode a solution is only accepted if cost < 1706. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Constant 'zero' expects 900 value(s) for dims [1, 1, 30, 30], got 1.
- 2. compile_score: ready=False cost=26477 err=None
- 3. compile_score: ready=True cost=26837 err=None
- 4. compile_score: ready=False cost=36301 err=onnxruntime.capi.onnxruntime_pybind11_state.Fail: [ONNXRuntimeError] : 1 : FAIL : Non-zero status code returned while running Conv node. Name:'safe_name_6' Status Message: kernel_shape is not compatible with W shape. kernel_shape: {1,1} W: {1,10,1,30} channels_last: 0
- 5. compile_score: ready=True cost=15421 err=None
- 6. compile_score: ready=False cost=None err=Output node must have exactly one input.
- 7. compile_score: ready=True cost=16637 err=None
- 8. submit: ready=True cost=16637 err=None
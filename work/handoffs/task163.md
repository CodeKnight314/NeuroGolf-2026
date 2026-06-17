# Handoff — task163

solved: False

## Synthesis

## TASK 163 SYNTHESIS

### RULE (VERIFIED 267/267 on all train+test+arc-gen)
The grid has separator rows/cols of 5s at rows 3,7 and cols 3,7, creating a 3×3 grid of 3×3 blocks. Color 4 appears in exactly one block (the "source"). The rule:
1. Find color 4's position (r4, c4)
2. Source block = the 3×3 block containing color 4 (block row r4//4, block col c4//4)
3. Target block position = (r4%4, c4%4) — the within-block coordinates of color 4
4. Output = source 3×3 block copied to target position, all other blocks zeroed, separator rows/cols of 5s preserved

### WHAT WORKS
Built an opset-11 ModelProto (48 nodes, 22 initializers) via onnx.helper that produces CORRECT output on all examples (verified with direct onnxruntime inference). The construction:
- ArgMax on channel-4 projections → find (r4,c4)
- Gather from lookup tables → delta_r, delta_c, tgt_br, tgt_bc
- Gather rows+cols from 11×11 slice with shifted indices → source 3×3 block
- Dynamic Pad (opset-11) to place 3×3 at target in 11×11
- Coordinate-based And/Greater/Less block mask + Where with separator constant
- Static Pad 11→30

### WHAT FAILS
The evaluate() scorer's profiler can't measure performance on opset-11 dynamic Pad ("Network performance could not be measured"). The compile_score spec compiler only supports opset-10 (static Pad attributes), so dynamic Pad specs fail there too.

### CONCRETE NEXT STEPS
To make this work within the scorer's constraints, need to **avoid dynamic Pad entirely** and use only opset-10 static ops:

**Approach A — 9 pre-padded constants + MatMul selector:**
- Pre-pad source 3×3 block to 11×11 for all 9 target positions as constants
- Use MatMul with one-hot(tgt_pos) vector to select the correct padded version
- Requires correctly computing src_r, src_c indices first, then using MatMul for the final selection

**Approach B — Copy 11×11 to 30×30 positions using Gather+Pad:**
- Gather the source block rows (3 rows from 11×11 via Gather) 
- Build 11-element Gather index that maps source row to target row position
- Pad static 11→30 at the end

**Approach C — Direct compile_score spec with static Pad:**
- Slice to 11×11, Gather 3 rows, Gather 3 cols → 3×3 block
- Pad 3→11 with *fixed* padding computed from target position... but target is data-dependent so this can't be static.

Best bet: Approach A or try writing the opset-11 model bytes directly through compile_score (it accepts spec_path but might also handle model bytes). Or investigate if the profiler issue is fixable (e.g., the model needs proper node names, or opset-14 compatibility).

The rule itself is rock-solid. The bottleneck is purely the ONNX graph construction fitting the scorer's constraints.


## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": null, "points": null, "params": null, "memory": null, "arc_agi": null, "arc_gen": null, "error": "Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(float)' of input parameter (safe_name_54) of operator (Where) in node (safe_name_55) is invalid.", "hint": "The graph failed ONNX validation. Check each op's exact opset-10 input/attribute layout with op_help('<Op>') \u2014 a common cause is passing as an attribute something opset-10 wants as an input."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. Type Error: Type 'tensor(float)' of input parameter (safe_name_54) of operator (Where) in node (safe_name_55) is invalid.
- 2. compile_score: ready=False cost=None err=Constant 'zr' expects 30 value(s) for dims [1, 10, 1, 3], got 1.
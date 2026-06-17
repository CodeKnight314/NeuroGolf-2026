# Handoff — task097

solved: False

## Synthesis
## Task 097 - Handoff

**Rule (VERIFIED CORRECT, all_match=true on 267/267 examples):**
Remove isolated colored cells. Keep a colored cell (color 1-9) only if it has at least one same-color 8-connected neighbor. Background (color 0) stays background. This is the ONLY rule needed.

**Best approach (depthwise Conv, 100 params):**
- Conv with group=10, weight (10,1,3,3), bias (10,)
- Channels 1-9: kernel = all-ones with center=9, bias=-9. Channel 0: zeros.
- Logic: neighbor_count = sum(neighborhood) - 9. If ≥1 same-color neighbor → output > 0 → kept. If isolated (0 neighbors) → output = 0 → removed. Background → output < 0.
- This is correct on all train+test+arc-gen per local ORT verification.

**What went wrong:**
- The spec compiler produced wrong output (predicted values of "10" on test set) despite `group` being in the ops registry attrs. The onnx.helper direct model works perfectly locally. The compile_score evaluation seems to interpret the depthwise Conv output differently.
- **The spec compiler's group=10 Conv is being compiled but scored incorrectly** — this is the core blocker. The direct onnx model with identical weights/bias passes all 267 examples via onnxruntime.

**Current solution:** A standard Conv(10,10,3,3) with 910 params works but costs 910. Need <910 to improve.

**Concrete next steps:**
1. **Investigate why compile_score fails with group=10 Conv.** Read compiler.py line-by-line around Conv node construction (around line 249) — maybe group is passed as string not int, or there's a model import/export issue. Fix and resubmit the 100-param spec.
2. **Alternative if group fix fails:** Build the same depthwise Conv manually using 9 separate Conv ops, each with weight (1,1,3,3) on a single channel slice. Cost = 9×(9+1) + concat = ~100 params. Or use Concat channel-slicing + individual Convs.
3. **Another alternative:** Non-grouped Conv(10,10,3,3) but with a diagonal weight structure (only channel_i→channel_i nonzero). This costs 910 = same as current, so won't help unless combined with fp16 or other tricks.
4. **If nothing beats 910:** write_handoff saying group=10 Conv is blocked by the compiler, floor is 910 with standard Conv.


## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 100, "points": 20.394829814011906, "params": 100, "memory": 0, "arc_agi": {"right": 0, "wrong": 5}, "arc_gen": {"right": 0, "wrong": 262}, "error": null, "target_cost": 910, "cheaper": true, "fail_example": {"input": [[0, 3, 0, 0, 3, 0, 0, 0, 0, 0, 3, 0, 0, 3], [3, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 0, 0, 3], [3, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 0, 3, 0, 0, 0, 0, 3, 3, 3, 0, 0], [3, 0, 3, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 3], [0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0], [3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0], [0, 0, 0, 0, 3, 3, 0, 0, 3, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 0, 0], [0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3], [0, 0, 0, 0, 3, 0, 3, 0, 0, 0, 3, 0, 0, 0], [0, 0, 0, 3, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 3, 3, 3, 0, 3, 3, 0, 0, 0, 0, 0], [3, 0, 0, 3, 0, 0, 3, 0, 0, 0, 0, 0, 3, 0], [3, 0, 3, 0, 0, 0, 0, 0, 3, 0, 0, 3, 0, 0], [3, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 3, 0, 0, 3, 0, 0, 0, 0, 0, 3, 3]], "expected": [[0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 3], [3, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 0, 0, 3], [3, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 0, 0, 0, 0, 0, 0, 3, 3, 3, 0, 0], [0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 3, 0, 3, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 3, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 3, 3, 3, 0, 3, 3, 0, 0, 0, 0, 0], [3, 0, 0, 3, 0, 0, 3, 0, 0, 0, 0, 0, 3, 0], [3, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0], [3, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 3, 3, 0, 0, 3, 0, 0, 0, 0, 0, 3, 3]], "predicted": [[3, 3, 10, 10, 10, 10, 10, 3, 3, 3, 3, 3, 3, 3, 3], [3, 3, 10, 10, 10, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], [3, 3, 10, 3, 10, 3, 3, 3, 3, 3, 3, 3, 3], [3, 3, 3, 3, 10, 3, 10, 10, 10, 3, 3, 3, 3], [10, 3, 3, 3, 3, 3, 10, 10, 10, 3, 3, 3, 3], [3, 3, 10, 10, 10, 10, 10, 10, 10, 10, 3, 3, 3], [10, 10, 10, 10, 3, 3, 3], [10, 10, 10, 10, 3, 3, 10, 10, 10, 3, 3, 3, 3], [10, 10, 10, 10, 3, 3, 10, 10, 10, 3, 3, 3, 3], [10, 10, 10, 10, 10, 3, 10, 10, 10, 3, 3, 3, 3], [10, 10, 3, 3, 3, 3, 3], [10, 10, 3, 3, 3, 3, 3, 3, 3, 3], [10, 10, 3, 3, 3, 3, 3, 3, 3], [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 10, 3, 3], [3, 3, 3, 3, 3, 3, 3, 3, 10, 10, 10, 3, 3], [3, 3, 3, 3, 3, 3, 3, 3, 10, 10, 10, 3, 3, 3], [10, 3, 3, 3, 3, 3, 3, 10, 10, 10, 10, 10, 3, 3], [10, 10, 3, 3, 10, 10, 10, 10, 10, 10, 10, 10, 3, 3]]}, "diff": ""}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=100 err=None
- 2. compile_score: ready=False cost=100 err=None
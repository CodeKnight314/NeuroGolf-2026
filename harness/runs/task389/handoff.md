# Handoff — task389

solved: False

## Synthesis
# Handoff — task389

solved: False

## Task 389 - Recolor: Replace color 5 with the other color, clear rest to 0

### Rule (VERIFIED: check_rule passes all 266/266 examples)
For each cell: if it's color 5, replace it with "the other color" (the single non-0, non-5 color present in the grid). All other cells become 0. There are always exactly 2 colors: color 5 and one other.

```python
def transform(grid):
    g = np.array(grid)
    colors = set(g.flatten()) - {0, 5}
    other = max(colors)
    result = np.zeros_like(g)
    result[g == 5] = other
    return result.tolist()
```

### Approaches Tried and Outcomes

**Approach 1: ReduceSum→ArgMax→Equal→Reshape one-hot × ch5 Slice → Mul (18 nodes)**
- Local onnxruntime eval: ✅ CORRECT on all 4 train+test examples
- compile_score / run_single: ❌ FAILS — produces value "10" at background cells
- `run_single` confirmed returning `[[10,10,10,3],[10,3],...]` — impossible from argmax (0-9)

**Approach 2: Replace Equal with Less(Abs(Sub(arange,oidx)),0.5) for one-hot (21 nodes)**
- Same result: local ✅, compile_score ❌ (same "10" pattern)

**Approach 3: Gather(identity_10x10, oidx) for one-hot instead of Equal**
- Same result: local ✅, compile_score ❌

**Approach 4: ArgMax with keepdims=0, different shapes**
- Same result: local ✅, compile_score ❌

### Root Cause Analysis
The disconnect is between `onnxruntime.InferenceSession(model)` (correct) and `run_single(model, grid)` (wrong). `run_single` uses `sanitize_model()` + `convert_to_numpy()` + `run_network()` + `convert_from_numpy()` — one of these transforms the graph or decodes differently. The "10" values suggest `convert_from_numpy` doesn't use simple argmax, or `sanitize_model` breaks the data-dependent routing (ArgMax→Gather/Equal chain).

### Concrete Next Steps for Next Model
1. **Bypass the sanitizer**: Build the ModelProto directly with `onnx.helper` (opset 14) and test with `evaluate(model, TASK)` instead of `compile_score`. The playbook says opset 14 IS legal and `onnx.helper` path works.
2. **Debug sanitize_model**: Import from the correct module path (not `neurogolf_utils` — find the actual import in the codebase) and compare original vs sanitized model graphs to see what breaks.
3. **Alternative construction**: Instead of ArgMax→one-hot→Mul, try a Conv-based approach that computes everything in one pass, avoiding data-dependent routing entirely. E.g., a 1x1 Conv with weight W[c_out, c_in] where c_out=5 row sums ch1-9 to get the other color index, then a second Conv maps that to the output. This avoids ArgMax/Gather/Equal chains.
4. **Look at task229 (cost 1409)**: Uses ArgMax on ReduceSum → Equal mask → Where, similar pattern. Check if its graph survives sanitize_model and how it avoids the "10" issue.
5. **Key invariant**: The current working solution (cost 1510) exists and passes. Any new graph must also pass `compile_score` (not just local eval). Always verify with `compile_score` or at minimum `run_single` before declaring victory.

### Best Partial
- Current working solution: cost 1510 (exists, passes all examples)
- My graphs: cost ~3800, pass local eval but fail compile_score (0/266)

## Best partial seen
- arc-gen/agi pass fraction: 0.0000
- best score: {"ready": false, "cost": 3823, "points": 16.751209266303587, "params": 37, "memory": 3786, "arc_agi": {"right": 0, "wrong": 4}, "arc_gen": {"right": 0, "wrong": 262}, "error": null, "target_cost": 1510, "cheaper": false, "fail_example": {"input": [[3, 3, 3, 5, 3], [3, 5, 3, 3, 3], [3, 5, 5, 3, 5], [3, 3, 3, 5, 3], [5, 5, 5, 3, 3]], "expected": [[0, 0, 0, 3, 0], [0, 3, 0, 0, 0], [0, 3, 3, 0, 3], [0, 0, 0, 3, 0], [3, 3, 3, 0, 0]], "predicted": [[10, 10, 10, 3], [10, 3], [10, 3, 3, 10, 3], [10, 10, 10, 3], [3, 3, 3]]}, "diff": ""}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=3823 err=None
- 2. compile_score: ready=False cost=3814 err=None
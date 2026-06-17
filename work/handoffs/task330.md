# Handoff — task330

solved: False

## Synthesis
## Task 330 - Recolor color-5 blobs by component size

### Rule (VERIFIED: check_rule 266/266 = 100% match)
All blobs are color 5. Find 8-connected components of color-5 cells. Size-6 components → color 2. ALL other components → color 1. Background (0) stays 0.

### Approaches Tried

**Approach 1: CC-labeling via iterative MaxPool + per-component enumeration (8 iterations)**
- Propagate labels via 9 iterations of MaxPool(3x3)+Where
- 8 enumeration rounds: ReduceMin to find root label, |labels-v|<0.5 for mask, Cast+ReduceSum for count, check if count==6, Where to assign color, Where to suppress label
- Result: correct but cost=35687 (needs <17737)
- **compile_score: ready:true, cost=35687, too expensive**

**Approach 2: CC-labeling + MatMul for size counting (current attempt)**
- 7 MaxPool iterations for label propagation
- MatMul: reshape labels to (100,1) and (1,100), Sub+Abs+Less for equality, Cast to float, MatMul with ones(100,1) to get per-cell component count
- 55 nodes total
- **Built spec at /tmp/spec330c.json but NOT yet compile_score'd**

### Key Cost Issue
- The MatMul creates a (100,100) float intermediate = 40000 bytes alone
- The 7 MaxPool iterations create 14 intermediates × 400 bytes = 5600
- Assembly overhead ~2000
- Total estimated: ~48000 — likely STILL too expensive

### What the current 17737-cost solution does (from dossier)
"Four MaxPool passes at different scales measure blob extent; ScatterND writes color decisions; Gather does LUT recolor in one op." Uses opset-14 with float Equal, ScatterND, Gather — NOT CC enumeration.

### Next Steps
1. **IMMEDIATELY submit /tmp/spec330c.json via compile_score** — it may work but likely too expensive
2. **If too expensive, try the 4-MaxPool-scale approach**: Use MaxPool at kernel sizes 3,5,7,9 (each operating on the original mask or labels, NOT iteratively) to create multi-scale "extent" features, then use those features + Gather/LUT to determine color
3. Consider using opset 14 (allowed) for float Equal, ScatterND, GatherND
4. The key insight the current solution likely uses: after 4 MaxPool propagations at different scales, the DIFFERENCE between scales reveals the blob extent, which maps to size via a simple LUT — avoiding expensive enumeration entirely
5. Consider the "separable output" trick: compute per-row and per-column features, combine in final op

## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 55734, "points": 14.071654347384424, "params": 919, "memory": 54815, "arc_agi": {"right": 4, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 17737, "cheaper": false, "note": "correct but NOT cheaper than the current 17737 (yours 55734). In optimize mode a solution is only accepted if cost < 17737. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Graph must have exactly one Output node (found 0).
- 2. compile_score: ready=False cost=None err=Unable to load ONNX model: [ONNXRuntimeError] : 10 : INVALID_GRAPH : This is an invalid model. In Node, ("output", Pad, "", -1) : ("safe_name_243": tensor(float),"safe_name_13": tensor(int64),) -> ("output": tensor(float),) , Error Node(output) with schema(::Pad:2) has input size 2 not in range [min=1, max=1].
- 3. compile_score: ready=True cost=55734 err=None
- 4. compile_score: ready=True cost=35687 err=None
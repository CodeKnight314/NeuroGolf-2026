# Handoff — task336

solved: False

## Synthesis
## Rule (VERIFIED: 31/31 match via check_rule)
1. Find bbox of color-5 shape (rmin,rmax,cmin,cmax via ArgMax on row/col occupancy)
2. Fill STRICT interior of bbox (cells inside bbox that aren't color 5) with color 8
3. Find gap on bbox perimeter (perimeter cell where input is 0, not color 5)
4. Set gap cell itself to 8
5. Draw ray from gap to grid edge: column ray if gap on top/bottom, row ray if gap on left/right

## What I tried
- Built full ONNX graph via onnx.helper (101 nodes, 1037 params). Hit opset versioning bugs: ReduceSum/Squeeze axes-as-attribute vs input. Fixed ReduceSum by keeping opset-10 style attrs, but Squeeze still failed on ORT.
- Then built spec JSON format directly (opset-10 compatible). Hit numpy float32 serialization error in json.dump — one-liner fix needed: `float(val)` for all tensor values.

## Closest partial
The spec JSON is at `/root/spec336.json` but needs the serialization fix. The fix is:
- In the `add_const` for "w30r", "w30c", "rg", "cg": convert `list(np.arange(30, dtype=np.float32))` to `[float(x) for x in range(30)]`
- In the "z113030" constant: already `[0.0]*900` so that's fine

## Concrete next steps
1. Fix the float32 serialization: change `list(np.arange(30, dtype=np.float32))` to `list(range(30))` (ints convert fine in JSON, graph compiler handles float conversion)
2. Save spec JSON and call compile_score
3. If it passes, submit immediately — this approach is ~1037 params + minimal memory vs current 4827 cost

## Current solution context
- Current cost: 4827 (iterative flood-fill with 21 Slice+Pad+Or passes)
- New approach: coordinate-based (ArgMax for bbox, coordinate comparisons for perimeter/interior/ray) — no iteration needed, should be much cheaper
- The graph has ~97 ops but only 1037 params and should have very few large intermediates since most work is on scalar/1-D values until the final Concat

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
# Handoff — task273

solved: False

## Synthesis
## Task 273: Fill Rectangle Interiors with Color 2

### Rule (VERIFIED: check_rule all_match=true on 266/266)
For each non-yellow cell (r,c), if there exists a yellow cell in all 4 strict diagonal quadrants (TL: r'<r,c'<c; TR: r'<r,c'>c; BL: r'>r,c'<c; BR: r'>r,c'>c), fill with color 2. Preserve all original cells. Multiple rectangles fill independently.

### Grid Facts
All 266 examples are 10×10 grids embedded in (1,10,30,30) tensors. Grid always at top-left.

### Approaches Tried

**1. CumSum-based (opset 14 via onnx.helper)** — Theoretically correct and cheapest (~5937 cost). FAILED because:
- Spec compiler rejects CumSum (not in opset-10 allowed ops)
- Direct onnx.helper build: ORT crashes with "And [ShapeInferenceError] Incompatible dimensions" when using `And` on bool outputs from CumSum→Greater pipeline. This appears to be an ORT 1.23.2 bug.
- Suggested fix from prior agent: replace `And(a,b)` with `Cast(a,FLOAT)*Cast(b,FLOAT)` (float mul avoids bool And bug). NOT YET TRIED.

**2. Four-quadrant approach with 19×19 Conv kernels** — DESIGNED but not compiled/tested:
- Slice input ch4 to (1,1,10,10), Pad 9 all sides → (1,1,28,28)
- 4 Convs with (19,19) kernels (each 361 params, 81 non-zero) detect yellow in each quadrant
- And-chain + Not(yellow) → interior mask
- Pad interior to (1,1,30,30), Where(interior, color_2_broadcast, input) → output
- Estimated cost: ~12K (1444 params + ~10K intermediates). Over budget vs 5937.

**3. MaxPool prefix/suffix approach** — DESIGNED but too many intermediates:
- 6 MaxPool ops for 2D prefix/suffix sums + 12 shift intermediates + 8 combination intermediates
- Estimated cost: ~15K. Over budget.

### Best Approach to Try Next
**Fix the CumSum solution (Option A from prior handoff):**
1. Build the CumSum graph with onnx.helper (opset 14) exactly as before
2. Replace ALL `And(bool_a, bool_b)` nodes with `Mul(Cast(bool_a,FLOAT), Cast(bool_b,FLOAT))` — this avoids the ORT And-on-bools bug
3. Replace `Greater(x, 0)` comparisons accordingly
4. Test with `lab.scorer.evaluate`

The CumSum approach needs only ~6 intermediates (yellow mask + 4 CumSums + shifted versions) at ~400 bytes each (10×10) = ~2400 bytes + ~100 params = ~2500 total. Much cheaper than any Conv/MaxPool approach.

### Key Technical Details
- CumSum attributes: `axis` (INT), `exclusive` (INT, 0 or 1), `direction` ("forward"/"reverse")
- Exclusive CumSum directly gives strict prefix sums (no shift needed)
- TL_strict = exclusive CumSum along rows then cols of yellow
- TR_strict = yellow_total_above - TL_inclusive_at_c (subtraction approach)
- OR float multiplication to avoid And-on-bools ORT bug
- For submission: can build ONNX via onnx.helper and evaluate with lab.scorer, OR try spec compiler if CumSum is somehow accepted

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
# Handoff — task204

solved: False

## Synthesis
## Task 204 - Frame Interior Fill

### Rule (VERIFIED via check_rule - 268/268 all_match)
Find rectangular frames (border of color 1, interior all color 0). Fill interior cells:
- **Frame side length ODD → fill with color 7**
- **Frame side length EVEN → fill with color 2**

All frames are square (confirmed across all examples). Verified on all 268 train+test+arc-gen examples.

### Current Solution
Cost 47250. Uses MaxPool+Neg erosion (x4), GatherND corner sampling, Mod+Equal for size classification, And chains. Needs to be beaten.

### What I Tried (all reasoning, no graph built)
1. **4-direction cumulative check**: For each 0-cell, check if there's a 1 above/below/left/right using shift-and-OR with doubling distances. Detects interior cells correctly but doesn't determine fill color parity.

2. **Erosion depth approach**: MaxPool dilation levels tell distance-to-border, but consecutive odd/even frames (e.g., 3×3 and 4×4) have IDENTICAL erosion depths at their centers, so depth alone can't determine parity.

3. **Count-of-cells approach**: Interior cell count = (n-2)². Odd count → odd frame → 7; even count → even frame → 2. But this is global, not per-frame (need connected-component labeling for per-frame counts).

4. **Row parity of borders**: fill=7 iff top_border_row and bottom_border_row have same parity. Requires computing nearest-1-above/below row indices per cell (scan operation).

### Key Difficulty
The fill color depends on frame SIZE parity, but most per-cell features (erosion depth, neighbor count) are identical for consecutive odd/even frames. The distinguishing feature is the COUNT of cells at maximum erosion depth (1 for odd frames, 4 for even frames), which requires per-frame connected-component analysis.

### Concrete Next Steps
1. **Build the 4-direction detection** (has_1_above/below/left/right via MaxPool with large kernels or shift+OR) to find interior cells
2. **For fill parity, try**: Use row_grid * ch1 to create "weighted" channel, then use CumSum (opset 11+ is legal per session intel) to compute prefix sums. The parity of the frame can be derived from the border row positions.
3. **Alternative fill approach**: Dilate ch1 with MaxPool(3×3) iteratively. After k dilations, remaining 0-cells in a frame have count (n-2-2k)². The parity of this count is always n%2 (when non-zero). Pick a level where the count is non-zero and check if it's odd/even. Since this is a global count, need per-frame isolation first.
4. **Simplest working approach**: Just implement the rule in a graph spec, even if bloated. The check_rule already proves correctness. Use compile_score + iterate on errors.

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
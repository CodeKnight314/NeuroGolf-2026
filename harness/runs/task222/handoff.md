# Handoff — task222

solved: False

## Synthesis
# Handoff — task222

## Rule (CONFIRMED — check_rule: 266/266 all_match)
Find the largest solid axis-aligned rectangle of a single non-zero color. Output only that rectangle (same color, same position), zero everything else. All grids are 16×16 (padded to 30×30).

## Current solution
- Cost: 40491
- Ops: [Conv, Relu, Slice, Cast, Pad]
- Dossier description: "Two Conv passes detect solid rectangle via uniform-neighborhood scoring; Relu gates out partial matches; second Conv confirms full rectangle."
- I do NOT have the actual spec JSON (no current_spec available).

## What I tried / learned
1. **Horizontal-run + vertical-consistency enumeration**: For each color c, compute horizontal runs via batched Conv (width checks), then for each height h compute vertical consistency of valid strips, then area = h×w. Requires ~153 Convs, ~3M+ intermediate bytes. Way too expensive.
2. **Batched rectangular-kernel Conv**: For each color, embed all (h,w) all-ones kernels into a single large Conv weight. Still requires ~300K+ bytes of intermediates per color. Too expensive.
3. **Histogram + MaxPool approach**: Compute column histogram H[r,c] via vertical Conv, then for each width find min-H via MaxPool(-H). Still O(n²) in grid size. Too expensive.

## Why it's hard
The largest-rectangle-in-binary-matrix problem is inherently O(n²m) with a stack algorithm. In opset-10 ONNX (no Loop, no CumSum), every rectangle-size check needs a separate Conv or MaxPool, producing large intermediates. The current 40491 solution must use a clever trick I haven't reverse-engineered.

## Concrete next steps for next model
1. **REVERSE-ENGINEER the current spec**: It costs 40491 with only [Conv,Relu,Slice,Cast,Pad]. Load it from solved_specs or work directories and analyze the weight tensors to understand the trick. The low cost suggests maybe 1-2 Conv ops with clever kernels + Relu gating, not exhaustive enumeration.
2. **Try golf_search on the current spec**: If you can find the spec file, run golf_search to auto-optimize (fp16, CSE, etc.) — it might beat 40491 without redesign.
3. **Build via onnx.helper**: The spec JSON compiler is limited to opset-10, but building via onnx.helper with opset≤14 opens CumSum, GreaterOrEqual, ScatterND etc. CumSum enables 2D prefix sums → O(n²) rectangle checking with fewer intermediates.
4. **Key observation for any approach**: Max grid is 16×16. A 16×16 grid has only 136 possible row-pairs. For each row-pair, the column-validity mask is a 1D binary vector of length 16, and the longest run of 1s gives the width. This could be ~136 × 16 = ~2K operations if done efficiently, but needs creative batching.
5. **Possible cheap trick**: Maybe a SINGLE large-kernel Conv with carefully crafted weights scores each cell by the area of its largest containing rectangle. The weights would encode row-pair × column-run contributions. If the kernel is (16,16) with 9 output channels (one per color), params = 9×16×16 = 2304 — very cheap. The scoring could work by: for each (row_offset, col_offset) in the kernel, weight = row_offset × col_offset if it represents a valid rectangle corner, else 0. This is speculative but worth trying.

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
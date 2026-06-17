# Handoff — task159

solved: False

## Synthesis
# Handoff — task159

solved: False

## Rule (VERIFIED - 265/265 all_match via check_rule)
The input always contains exactly 2 colored objects (besides background):
1. A **hollow rectangle** (frame) — one color, border-only
2. A **3×3 pattern** — another color, small object

**Output** = frame-sized grid where:
- Border = frame color
- Interior = the 3×3 pattern tiled/scaled to fill (scale factor = (frame_size-2)/3 per axis)

## Verified transform function:
```python
def transform(grid):
    inp = np.array(grid, dtype=np.int32)
    colors = np.unique(inp[inp > 0])
    for c in colors:
        mask = (inp == c)
        r_idx = np.where(mask.any(axis=1))[0]
        c_idx = np.where(mask.any(axis=0))[0]
        r0, r1, c0, c1 = r_idx[0], r_idx[-1], c_idx[0], c_idx[-1]
        if r1 > r0 + 1 and c1 > c0 + 1:
            interior = inp[r0+1:r1, c0+1:c1]
            pixel_count = mask.sum()
            expected_border = 2*(r1-r0+1) + 2*(c1-c0+1) - 4
            if pixel_count == expected_border and (interior == 0).all():
                frame_color, frame_r0, frame_r1, frame_c0, frame_c1 = c, r0, r1, c0, c1
            else:
                pattern_color = c
                pattern_sub = inp[r0:r1+1, c0:c1+1].copy()
    fh = frame_r1 - frame_r0 + 1
    fw = frame_c1 - frame_c0 + 1
    ph, pw = pattern_sub.shape
    sr, sc = (fh-2)//ph, (fw-2)//pw
    out = np.zeros((fh, fw), dtype=np.int32)
    out[0,:] = out[-1,:] = out[:,0] = out[:,-1] = frame_color
    for pr in range(ph):
        for pc in range(pw):
            out[1+pr*sr:1+(pr+1)*sr, 1+pc*sc:1+(pc+1)*sc] = pattern_sub[pr, pc]
    return out.tolist()
```

## Current solution status
- **Current cost: 89321** (uses ArgMax LUT + 4105-element lookup + Gather/Where)
- Must beat 89321 to accept

## Proposed cheaper construction (NOT yet built into spec)
Build the output from components using MatMul routing:
1. **Detect frame channel**: ReduceSum per channel → ArgMax (exclude ch0 via subtraction)
2. **Frame bbox**: row_sum/col_sum of frame channel → ArgMax for r0,r1,c0,c1
3. **Pattern channel**: similar, the other non-zero channel
4. **Pattern bbox + 3×3 extract**: Slice from pattern channel
5. **Row/Col indicators**: Precompute lookup tables for sr=1..9 (each (30,3)), Gather by sr → (30,3)
6. **Tiled pattern**: row_indicator @ pattern_3x3 @ col_indicator.T → (30,30)
7. **Border mask**: coordinate comparisons with frame bbox → (1,30,30)
8. **Three masks**: bg, border, pattern → stack to (3,900), route via MatMul with (10,3) one-hot matrix → output_flat (10,900) → reshape (1,10,30,30)

Estimated cost: ~50-60k (36k output floor + ~15k intermediates + ~5k params). Must beat 89321.

## Concrete next steps
1. Build the ONNX graph in Python via onnx.helper (the JSON spec is too tedious for ~100 nodes)
2. Use `compile_graph` + `evaluate` to test, then `compile_score` to finalize
3. Key optimization: precompute row_indicator/col_indicator lookup tables for sr=1..9 as constants (saves ~30 ops of runtime construction)
4. Float16 intermediates could halve memory cost if needed
5. **Alternative simpler approach**: Try golf_search on the current 89321 solution first — it may auto-optimize significantly via CSE/fp16/folding


## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
# Handoff — task042

solved: False

## Synthesis
# Task 042: Green pairs/blocks → azure phantoms

## VERIFIED RULE (266/266 via check_rule)
Two groups of green (3) cells appear on a diagonal. For each group:

**Pairs (2 diagonal cells):** For pair at (r,c)↔(r+1,c+dc) where dc=±1:
- Upper cell (r,c) → azure at (r-1, c+2*dc)
- Lower cell (r+1,c+dc) → azure at (r+2, c-dc)

**Blocks (n×n squares, n≥2):** All cells shift uniformly by (±n, ±2n):
- Upper block: row_shift=-n, col_shift=+sign(lower_col-upper_col)*2n
- Lower block: row_shift=+n, col_shift=-sign(lower_col-upper_col)*2n
- Shifts are always negatives of each other. Blocks always come in same-size pairs.

Key: pairs are standalone (row_count=1, col_count=1 for each cell). Blocks have row_count≥2 AND col_count≥2 for each cell. Groups connect via 8-adjacency (so a pair next to a block merges into one CC), requiring block detection BEFORE grouping.

## WHAT WORKED
- **Numpy transform verified 266/266:** Detect square blocks first (scan k×k green squares, k≥2), mark block cells, remaining cells form diagonal pairs. Pairs generate azure via per-cell offset rule. Blocks generate azure via uniform shift with col_dir from relative block positions.

## WHAT FAILED / NOT YET TRIED
- **Single 9×9 or 10×10 Conv:** Can't express the data-dependent block shift (needs global info: other block's column position). 9×9=8100 params < 8230 but rule is inexpressible as single linear op.
- **Previous solver's 53-node spec:** Had bugs (reserved 'output' name, wrong ConvTranspose shift directions, incomplete block orientation detection). Never got to compile_score.
- **"All 4 shifts" approach for blocks:** Trying (±n,±2n) for all blocks and filtering produces false positives that can't be removed without knowing the other block's position.

## CHEAPEST VIABLE APPROACH
The current solution at cost 8230 uses 6 Conv+ConvTranspose pairs + Or + And+Not. To beat it:

1. **Pair detection (cheap):** Single 5×5 Conv (1000 params) detecting all 4 pair→azure mappings in one kernel. Kernel positions: DR-upper(3,0)+(4,1), DR-lower(0,3)+(1,4), DL-upper(3,4)+(4,3), DL-lower(0,1)+(1,0). Output channel 8 = azure mask.

2. **Block detection + shift (expensive but required):** Use Conv to detect n×n blocks, then ConvTranspose or Pad+Slice for each shift direction. Need to handle col_dir via the relative position of the two blocks—this requires the multi-Conv approach from the current solution.

3. **Block size handling:** Scan for 2×2 (kernel [[1,1],[1,1]]) and 3×3 (kernel 3×3 ones) blocks separately. For each size, handle both col_dir=+1 and col_dir=-1.

4. **Combine:** Or all azure candidates, And+Not(green) to filter, Concat with green channel for final output.

## CONCRETE NEXT STEPS
1. Build the 5×5 pair Conv kernel and verify it handles all pair examples alone
2. Add block handling: for each (block_size, col_dir) combo, use Conv to detect blocks + ConvTranspose/Pad to shift
3. The tricky part is that col_dir is data-dependent—try: detect blocks, for each block compute its centroid row, use row to determine upper/lower, then try both col_dir values and filter by checking which produces azure NOT overlapping green AND forming a valid pattern
4. Build spec as JSON, compile_score, iterate on diff/hint feedback
5. Key cost lever: keep intermediates small (work with (1,1,30,30) masks where possible, only expand to (1,10,30,30) at output via Concat)

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
# Handoff — task355

solved: False

## Synthesis
TASK 355 - VERIFIED RULE (check_rule 267/267 all_match):
1. Find outlier color = least frequent color in grid
2. Find rectangular region boundaries by voting: for each adjacent row pair, count columns where non-outlier colors differ; if >50% differ, it's a row boundary. Same for column boundaries.
3. Count outlier pixels per region
4. Output the dominant (non-outlier) color of the region with the most outlier pixels

APPROACHES TRIED:
- Per-column/per-row mode for boundary detection: FAILS because larger region dominates row/col mode, creating spurious boundaries (e.g., Ex2 top-left color 1 gets hidden by larger right-half color 5)
- Voting-based boundary detection (my check_rule): WORKS perfectly, 267/267
- Bounding box approach (each color = one rectangle, count outliers in bbox): CORRECT but graph construction expensive
- Prefix sum for efficient rectangle queries: Correct but 3 × (30,30) intermediates = ~11KB memory alone
- Conv affinity approach (3×3 depthwise conv): Correct but (1,10,30,30) intermediate = 36KB, too expensive

COST ESTIMATES for graph constructions:
- Prefix sum approach: ~19-24KB memory + params ≈ 19-24K cost (vs target 11795)
- MatMul approach with bounding boxes: ~18-22KB (vs target 11795)
- Current solution uses ArgMax+MatMulInteger+Where+Pad at cost 11795

WHAT DIDN'T GET DONE:
- Never compiled a graph spec - spent too long on rule derivation and cost estimation
- The graph construction is complex (~30+ nodes) and I couldn't get the cost below 11795
- golf_search was never tried on a working spec

NEXT STEPS:
1. Build the graph using the verified rule, targeting the prefix-sum or MatMul approach
2. Use compile_score to test, iterate on hints/diffs
3. Run golf_search immediately on any correct spec - it may auto-optimize below 11795
4. Key optimization: use INT8 casts + MatMulInteger to halve memory for mask intermediates
5. Alternative: study the current solution's exact construction (ArgMax boundaries + MatMulInteger counting) and replicate more efficiently

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
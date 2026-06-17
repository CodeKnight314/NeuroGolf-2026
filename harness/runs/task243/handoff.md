# Handoff — task243

solved: False

## Synthesis
# Task 243 Handoff

## Solved: NO (correct solution exists at cost 108967, need cheaper)

## Rule Hypothesis
The transform replaces most zeros with 1, preserving all non-zero values. Zeros that STAY 0 are determined by an **iterative 8-neighbor dilation** from non-zero cells, with a WHERE condition that prevents filling certain zeros. The current working solution (108967 cost) uses "Repeated MaxPool+Where cascade dilates nonzero regions to label connected zeros as 1; 28 Max ops merge per-step results without branching."

## Key Data Findings
- ~83% of zeros become 1, ~17% stay 0
- All non-zero values are perfectly preserved
- Train sizes: 13×13, 15×15, 16×16; test is 16×16

### Stay-zero cells analysis (4-connected zero components):
- Ex0: stay components sizes [1,1,1,2], fill component size [90] — cleanly separated by size
- Ex1: stay sizes [1,1,1,1,1,2,2,3,3], fill sizes [1,1,1,2,4,4,9,9,10,12,14,30] — OVERLAP
- Ex2: stay sizes [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,3,3,3,3,5], fill sizes [1,1,1,1,1,2,2,3,5,5,6,9,31] — OVERLAP
- **Component size alone cannot separate stay from fill**

### 8-connected zero components:
- Ex0: 0 violations (all cells match "boundary touch" rule)
- Ex1: 1 stay cell off-boundary (isolated at (3,1)), 0 fill off-boundary
- Ex2: 2 fill cells off-boundary (size-2 component), 0 stay off-boundary
- Ex3: 1 stay cell off-boundary (isolated), 0 fill off-boundary
- **Nearly perfect but not exact**

### Critical observation: isolated zeros (size-1 in 4-connectivity)
- Some isolated zeros STAY: (3,1), (4,8), (0,3), (0,9), (5,2) in Ex1
- Some isolated zeros FILL: (4,10) in Ex1
- These are **locally identical** (all have nz4=4, z4=0) but different outcomes → **rule depends on global context**

## Approaches Tried
1. **4-connected component touching boundary → stay**: WRONG — big component touches boundary but fills
2. **Largest 4-connected component fills**: Works for Ex0 only, fails Ex1-3 (overlap in sizes)
3. **Iterative 8-dilation + "fillable if has zero 4-neighbor"**: 264/265 on Ex0 (only (5,11)-(5,12) wrong)
4. **Component size ≥ 3 fills**: 4/265 correct (Ex1 has size-3 stay components)
5. **8-connected component touches boundary → fill**: 1-2 violations per example
6. **4-connected component size threshold**: Various thresholds, all fail due to size overlap

## Closest Partial
The iterative dilation with "fillable = has at least one zero 4-neighbor in original" gets 264/265 on Ex0 (only (5,11)-(5,12) wrong — a 2-cell pocket). Combined with 8-connected boundary analysis (near-perfect), this suggests the rule involves iterative propagation with a condition on the zero's neighborhood structure.

## Concrete Next Steps
1. **The working solution EXISTS at 108967** — first priority is understanding its exact rule by examining the compiled ONNX graph or running it on test cases
2. Try: iterative dilation where fillable = (z4 >= 1 AND NOT isolated in 8-connectivity) or similar compound condition
3. Try: the WHERE condition might be based on 8-neighbor non-zero count threshold (e.g., fill if nz8 >= 5)
4. The rule may involve **two-phase**: first fill "easy" zeros (high nz8), then iteratively fill reachable remaining zeros
5. Try looking at the MaxPool+Where cascade structure — the 28 Max ops suggest ~5 rounds of 3x3 dilation with some masking condition applied each round


## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
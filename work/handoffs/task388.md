# Handoff — task388

solved: False

## Synthesis
## Task 388 - Scale 2x with column-based recolor to color 8

### Rule (VERIFIED: 266/266 all_match)
For each column of the input: if the column has ANY nonzero cell, replace all background (color 0) cells in that column with color 8. Then tile the result 2x2 (np.tile(processed, (2,2))). Output is always 2x input in both dimensions.

### Why this is correct
- Example 1: 3x3 → 6x6 ✓ (columns 0,2 have nonzero → bg cells become 8; col 1 all-zero → stays 0)
- Example 2: 6x6 → 12x12 ✓ (cols 0,1,5 have nonzero 5s → bg→8; cols 2-4 all-zero)
- Example 3: 2x2 → 4x4 ✓ (col 1 has 4 → bg→8)
- Test: 4x4 → 8x8 ✓
- check_rule: all 266 examples pass

### What I tried
1. Built a plan: Conv (sum channels 1-9) → ReduceMax over rows → Greater → Cast → Mul with channel 0 → Where(recolor,color8,input) → Gather×2 for tiling
2. Estimated cost ~119K bytes — way over the 6468 target
3. Tried to find zero-intermediate constructions (MatMul factorization, ConvTranspose embedding) but the recoloring is data-dependent so it can't be baked into a fixed linear op
4. Never actually compiled a spec or called compile_score/golf_search

### Key cost insight I missed
The current solution costs only 6468, meaning it has essentially ZERO full-grid (1,10,30,30) intermediates (each = 36KB). My approach creates 3+ such intermediates. The current solution uses "Conv + GreaterOrEqual + 19 Pad ops + Where" — likely computing everything on small tensors and producing the final (1,10,30,30) output in the last op (memory=0).

### Concrete next steps
1. **First: call `cost_breakdown` on the current solution spec** to understand its cost structure
2. **Call `similar_solutions`** to find cheaper constructions from related tasks (task019 cost 38458 does similar column-based logic)
3. **Try the simplest correct graph**: just enough nodes to express the rule, use golf_search to optimize, and submit if it beats 6468
4. **Key optimization**: avoid (1,10,30,30) intermediates — compute column mask as (1,1,1,30), use broadcasting in the final ops, and name the last op "output"
5. If no improvement possible, write_handoff with the floor reason

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
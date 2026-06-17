# Handoff — task279

solved: False

## Synthesis
## Task 279 - Fill with new color (enclosed regions → 8)

### Rule (VERIFIED CORRECT on all 266 examples via check_rule)
A connected component of non-background cells (color ≠ 9) gets recolored from 1→8 if and only if it **encloses at least one background cell** (color 9). "Encloses" means the bg cell cannot reach the grid border through bg cells only (4-connectivity flood fill).

All non-bg cells in the input are color 1 (single non-bg color). The grid background is color 9.

### Verification
```python
check_rule returned {right: 266, wrong: 0, total: 266, all_match: true}
```

### Why I couldn't beat cost 26330
The rule fundamentally requires:
1. **Flood fill** of bg from grid border (to identify "exterior" vs "enclosed" bg) — needs ~15 iterated MaxPool3x3 passes through a 30×30 grid
2. **Component propagation** from seeds (non-bg cells adjacent to enclosed bg) to find full components — another ~15 MaxPool3x3 passes

Each pass produces a (1,1,30,30)=3600-byte intermediate. With ~5 ops per pass × 30 passes = ~150 intermediates ≈ 540K bytes of memory, far exceeding the 26330 cost target.

### Current solution approach (from dossier hint)
"Chained MaxPool (15 pools) dilates each shape's footprint; size comparison via Or+Cast selects which shape is largest; Where writes 8 vs 1." This appears to be a different construction that achieves the same result on all examples at cost 26330.

### Suggested next steps
1. **Reverse-engineer the current 26330 solution** — it must use a clever trick that avoids the full flood-fill cost. Understanding it is key to optimizing.
2. Consider whether the enclosure check can be approximated or decomposed into cheaper ops.
3. The playbook says "CC-LABELING IS FEASIBLE" via iterated MaxPool+Where with label propagation, but the cost needs to fit under 26330.
4. Consider float16 intermediates (halves memory: 3600→1800 bytes per intermediate) — might bring the flood-fill approach within budget.

### Example analysis
- Ex1: 2 components, sizes 10 and 8. Size-10 (square ring) encloses 1 bg cell → becomes 8. Size-8 (plus) doesn't enclose → stays 1.
- Ex2: 6 components. Sizes 12,6,11,8,2,2. Components of size 12,11,8 enclose bg → become 8. Sizes 6,2,2 don't → stay 1.
- Ex3: 5 components. Only the largest (13 cells) encloses bg → becomes 8.
- Ex4: 7 components. Sizes 16,11,9,11,8,3,2. Sizes 16,9,11 enclose bg → become 8. Sizes 11,8,3,2 don't → stay 1.

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
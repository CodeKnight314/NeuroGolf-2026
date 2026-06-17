# Handoff — task139

solved: False

## Synthesis
## Task 139 - Fill Bounding Boxes of Connected Components

### Rule (VERIFIED: check_rule passed all 265 examples)
For each connected component of non-zero cells (8-connectivity), fill ALL empty cells within its bounding box with color 7 (orange). Original non-zero cells (color 4/yellow) stay unchanged.

### Verified with check_rule: 265/265 correct

### What I tried:
1. **"Shadow ray" / cardinal direction coverage** - Checked if cell has non-zero above/below/left/right. FAILED: cell (2,1) in train 0 has no non-zero below in its column, yet is filled. Same issue with (3,0).
2. **Per-row/per-col span intersection** - Compute min/max col per row, min/max row per col. FAILED: col 1 only has non-zero at row 1, so max_row[1]=1, but cell (2,1) at row 2 IS filled. The per-row/per-col spans don't capture component-level bounding boxes.
3. **Diagonal shadow coverage** - 8-directional rays. FAILED: cell (4,3) between two clusters gets false positive because diagonal rays from different clusters cross.
4. **Density/threshold approaches** - 3x3 or 5x5 window density. FAILED: can't distinguish cells inside a cluster bbox from cells between clusters.
5. **Morphological closing** (dilate+erode). FAILED: doesn't fill the full bounding box.

### Root cause of difficulty:
The rule requires **connected-component-aware** bounding boxes. Cells between two clusters (like (4,3) in train 0) have non-zero neighbors from BOTH clusters but must NOT be filled because they're outside each component's bbox. Without CC labeling, global direction checks produce false positives.

### Concrete next steps:
1. **Implement CC labeling** using the playbook technique: `labels = Where(mask, -arange(900).reshape(1,1,30,30), -999)` then iterate ~10x `[MaxPool(3x3,strides=1,pads=1,1,1,1) -> Where(mask, Max(pooled, labels), labels)]`
2. **Compute bbox per component**: For each cell with label L, check if there exists a same-label cell above, below, left, and right. This can be done by: for each direction, shift labels and compare with original labels using Equal, mask with occ, then reduce.
3. **Simpler bbox approach after CC**: Once labels converge, for each label L, the bbox cells are those where: `(row >= min_row_of_L) AND (row <= max_row_of_L) AND (col >= min_col_of_L) AND (col <= max_col_of_L)`. Compute min/max via label-keyed reductions.
4. **Alternative cheaper approach**: Since the current spec costs 3630, try to beat it with the CC approach. The key cost savings: use the label values directly. After CC convergence, a cell (r,c) is inside bbox of its component iff there exist cells with the SAME label at rows both ≤ r and ≥ r, AND at cols both ≤ c and ≥ c. This can be computed with shifted comparisons without explicit bbox computation.

### Current cost: 3630 (to beat)
### check_rule: ALL 265 examples PASS with the bounding-box-of-CC rule

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
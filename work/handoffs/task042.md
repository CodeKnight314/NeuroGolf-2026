# Handoff — task042

solved: False

## Synthesis
## Task 042: Green pairs → azure phantoms

### VERIFIED RULE (266/266 on all train+test+arc-gen via check_rule):
The task has green (3) blocks of varying sizes (1×1 pairs up to n×n blocks) in two diagonal orientations (DR and DL). For each green block, place azure (8) "phantom" reflections:
- **Pairs (n=1):** For each green cell at (r,c) with diagonal green neighbor at (r+dr,c+dc), place azure at (r-dr, c+2*dc)
- **Blocks (n>1):** For cells in the upper group (above centroid), phantom = cell + (-n, ±2n). For lower group, phantom = cell + (n, ∓2n). Sign depends on DL vs DR orientation (determined by upper group centroid column relative to overall centroid). Use contiguous green run width in each row as `n`.

### APPROACHES TRIED:
1. **Single Conv(10→10, 7×13)** with all detection weights: FAILS due to false positives — shared offsets between different phantom types cause 2 unrelated green cells to trigger phantom detection. Verified false positives in numpy simulation.
2. **Multi-Conv+ConvTranspose pairs** (current solution at cost 8230): The existing solution uses 6 Conv+ConvTranspose pairs. Each Conv detects one direction pattern (3×3 kernel), ConvTranspose shifts to phantom position (5×5 kernel). 4 pairs for diagonal pairs + 2 for blocks. Or merges all, And+Not filters green cells.

### SPEC BUILD STATUS:
- Built a 53-node spec (`spec042.json`) implementing the 6 Conv+CT approach
- Hit a compile error: node id 'output' is reserved — just rename it to something else (e.g., 'final') and let the output auto-rename
- The spec needs debugging: (1) fix the reserved name, (2) verify ConvTranspose shift directions are correct, (3) the block detection uses a single horizontal kernel but needs to distinguish n=2 from n=3 blocks (current implementation may create wrong phantoms for n=3 cells shifted by n=2 offset), (4) the orientation detection for blocks (DL vs DR) is not implemented

### CONCRETE NEXT STEPS:
1. Fix 'output' → 'final' in the spec JSON
2. Test with compile_score, iterate on errors
3. Key concern: block Conv detects ALL cells in runs ≥2 (including n=3), but CT shifts by both n=2 AND n=3 offsets — n=3 cells get wrong n=2 phantoms. May need separate Conv for n=2 only (kernel [1,1,0]+[0,1,1] threshold ≥2 AND <3) or use the verified numpy rule to check if block phantom false-positives are actually filtered by And+Not (they aren't — they land on background)
4. The cheapest path may be ConvTranspose(10→10, 5×5) for pairs only (cost ~2510) plus separate handling for blocks, or building the whole thing in onnx.helper directly to debug incrementally
5. Alternative: use the SPEC compiler's spec_path approach with a fixed version of spec042.json

## Best partial seen
- arc-gen/agi pass fraction: -1.0000
- best score: {}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Node id 'output' is reserved.
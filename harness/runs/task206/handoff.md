# Handoff — task206

solved: False

## Synthesis

## Rule (VERIFIED: 266/266 exact match via check_rule)
Find the single marker pixel (color 5). Find the bounding box of the remaining colored shape (colors 1-9). Remove the marker. Copy the shape's bounding box content to position (marker_row-1, marker_col-1), overlapping with any existing content.

## Current solution (cost 50085)
Uses ArgMax to find marker, ReduceMin/ReduceMax for shape bbox, Sub+Add for offset, Pad to place copy, Or to merge. This is the solution to beat.

## My attempt (cost 304253 - correct but ~6x more expensive)
I built an opset-10 graph using flat representation (1,10,900) + Gather for data-dependent shifting. It correctly copies the shape bbox to (marker-1, marker-1) and removes the marker. Cost breakdown: 2757 params, 301496 memory bytes from ~70 intermediate (1,10,30,30) or (1,1,1,900) tensors + 25 constants.

## Why it's expensive
My approach creates ~70 ops with many intermediate tensors (each (1,10,30,30) = 36KB or (1,1,1,900) = 3.6KB). The flat-row/flat-col/flat-idx constants alone are 10.8KB of params. The Gather-based shift is powerful but requires too many intermediates.

## Key insight for next steps
The current 50085 solution likely uses a simpler pattern - possibly:
1. ArgMax finds marker position → scalar offsets
2. ReduceMin/ReduceMax find shape bbox → scalar bounds  
3. The bbox is small (typically 3x3 to 3x3), so a small fixed-size approach could work
4. The key is to AVOID full-grid intermediates - work with the small bbox directly

## Concrete next steps
- Study similar_solutions more carefully - task007 (cost 5058) uses Slice+Conv+Pad for a related copy pattern
- Consider: if the bbox is always small (≤9x9), gather just those cells, shift them to (mr-1,mc-1) via a simple offset, and write back
- The cheapest "clear_colors" task129 costs 466 using ReduceSum+ArgMax+OneHot - study that pattern
- Use the GATHER-TO-SMALL-K pattern from the playbook: localize bbox top-left, build small index vectors, Gather just the bbox region (small intermediates), then Pad back to 30x30 as the final output


## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 304253, "points": 12.374385128886596, "params": 2757, "memory": 301496, "arc_agi": {"right": 4, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 50085, "cheaper": false, "note": "correct but NOT cheaper than the current 50085 (yours 304253). In optimize mode a solution is only accepted if cost < 50085. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=True cost=304253 err=None
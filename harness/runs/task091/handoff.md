# Handoff — task091

solved: False

## Synthesis
# Task 091 — Optimize Mode (ALREADY SOLVED at cost 41335)

## Rule (VERIFIED 266/266 — DO NOT CHANGE)
Crop the bounding box of color-5 cells, expanded by 1 row on top and bottom, keeping the same columns. Formally:
- Find bbox of color 5: rmin, rmax, cmin, cmax
- Output = input[max(rmin-1,0) : min(rmax+1,29)+1, cmin : cmax+1]

## Current Solution
- Cost 41335, uses ReduceMin/ReduceMax on nonzero coords + Less+Where + Gather
- Must beat 41335 to be accepted

## My Approaches & Outcomes
1. **Full Gather approach** (arange(30) indices): Correct (4/4 local, but NOT tested via compile_score for arc-gen). Cost = 81394 (too high). Two Gather nodes produce (1,10,30,30) intermediates = 72KB memory.
2. **K=16 Gather-to-small-K approach**: Gather only 16 indices instead of 30, reducing intermediates from (1,10,30,30) to (1,10,16,16). Estimated ~30KB memory. **NOT YET COMPILED** — failed due to missing output node (the Pad op was the last node but I forgot to add an output node referencing it).

## Concrete Next Steps
1. Take the spec at `spec091.json` and add an output node: `{"id": "out", "kind": "output", "inputs": ["masked_pad"]}` referencing the Pad node.
2. The Pad node is currently named "out" — rename it to something like "padded", then add proper output node.
3. compile_score the fixed spec. If cost < 41335 and ready:true, submit immediately.
4. If K=16 isn't enough margin (some arc-gen example has output >16 rows), increase K to 20.
5. If still too expensive, try fp16 intermediates (Cast input to fp16, all intermediates fp16, final Cast back to fp32 as output) to halve memory.
6. The 30-range arange for weighted ArgMax could be replaced with a smaller constant (just [0..29] as float, 30 elements = 120 bytes, negligible).

## Verified Facts
- Rule works on all 266 examples
- Max output on train+test is 10×7 (K=16 is safe margin for known data)
- K=16 intermediates: Gather rows = 19200B, Gather cols = 10240B, mask = 1024B → ~30KB total
- The compile_score target is cost < 41335 (current solution cost)


## Best partial seen
- arc-gen/agi pass fraction: 1.0000
- best score: {"ready": true, "cost": 81394, "points": 13.6929431607998, "params": 118, "memory": 81276, "arc_agi": {"right": 4, "wrong": 0}, "arc_gen": {"right": 262, "wrong": 0}, "error": null, "target_cost": 41335, "cheaper": false, "note": "correct but NOT cheaper than the current 41335 (yours 81394). In optimize mode a solution is only accepted if cost < 41335. Cut more."}

## Attempt trail (verifier results)
- 1. compile_score: ready=False cost=None err=Output node must have exactly one input.
- 2. compile_score: ready=True cost=81394 err=None
- 3. compile_score: ready=False cost=None err=Graph must have exactly one Output node (found 0).
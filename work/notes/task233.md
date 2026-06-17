# task233 — patch-stamp hole repair (cost 125348, PARKED: rule SOLVED 266/266, ONNX infeasible-expensive)

RULE (verified 266/266, ref solver /tmp/ng/solve233e.py logic, r41 session):
Input: big 2-colored rect (largest 2-comp bbox) with hole clusters +
small 3x3 patches scattered outside (each: 2-cells + special-color
cells; pure-2 patches exist; patches REUSED across clusters; 2-masks
can be DISCONNECTED). Output = the rect cropped, holes filled:
1. candidate placements: (patch, orientation in D4, window pos): the
   3x3 window's hole pattern == the oriented patch's 2-mask EXACTLY
   (window may touch rect edge), AND containment: no hole 8-adjacent
   to the window's holes from outside the window.
2. same-footprint tie-break: ROTATIONS BEFORE REFLECTIONS
   (identity, rot90, rot180, rot270, then the 4 flips), then lex pos.
3. EXACT COVER across footprints by unit propagation: hole covered by
   exactly one candidate -> force it, kill overlapping candidates;
   repeat. (Disconnected 2-masks make subset-footprint fakes possible:
   arc-gen 34's rotated 5-patch matches 4 of the 4-patch's 5 holes.)
4. stamp: window := oriented patch (2s onto holes, specials onto the
   previously-2 cells). Unmatched/pure-2 clusters: plain 2-fill.
Output size = rect dims (DYNAMIC crop).

ONNX assessment (why parked): needs up-to-8 patch extractions at
dynamic positions (iterative argmin x8), 8 orientations each -> 64
runtime 3x3 +/-1-kernels, equality-conv over the hole plane
((1,64,~20,~20) f32 ~100-150K memory alone), THEN data-dependent
exact-cover propagation (sequential, no bounded-iteration trick found)
and a dynamic output crop. Est >100K cost and days of build for +0.74
max. Revisit only with a fundamentally cheaper matching formulation
(e.g. if clusters/patches turn out 1:1 in hidden sets and cover can be
dropped: stamp-all-containment-matches was 257/266 — NOT enough).

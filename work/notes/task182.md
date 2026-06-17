# task182 — recolour field shapes matching a boxed template (PARKED: CC)

**Status: PARKED (shape matching = connected components). Current 47587
(canon). Triaged r70, not attempted.**

## Rule (eyeballed, same-size, fixed 20x20, palette has colour 5 box)
A colour-5 rectangular box encloses a TEMPLATE shape in colour K (e.g.
a plus of 2s, or a 3x3 block of 3s). Scattered in the field are several
shapes drawn in colour 1. Output: recolour each field shape to K **iff
it is congruent to the template**; non-matching 1-shapes stay 1. (The
box and its template are unchanged.)

## Why it's hard
Requires (a) extracting the template shape inside the 5-box, (b)
segmenting each field 1-shape as a connected component, (c) testing
shape congruence (translation-invariant equality) per component. That's
connected-component + shape-hashing — not expressible as a cheap local
/ separable / periodic construction. Hard-detection family (cf.
task192/204/222).

## Next angle (if revisited)
Cross-correlation (Conv) of the field-1 mask with the template kernel:
a component matches where the correlation hits the template's pixel
count AND the component's own size equals that count (to reject
supersets). Robustly isolating per-component size still needs CC.
Avgdiff is small (~9-18 cells) so EV of a correct cheap build is ~+1,
but the matching step is the blocker.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 47587→30410 (+0.448 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Andx38, Equalx37, Orx10, Castx6, ReduceSumx6, Greaterx4, ReduceMaxx4, Convx3, Wherex3, Slicex2
- working mem by dtype: f16:16264B, bool:6873B, f32:3600B, u8:2663B
- dominant tensor: match_score [1, 10, 16, 16] f16 (5120B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction

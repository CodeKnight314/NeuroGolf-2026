# task191 — dihedral pattern-match boxing (cost 34512, AUDITED r59: rule SOLVED, golf ~break-even, parked)

RULE (numpy-verified 267/267, solver in this note's session): 23x23;
one solid 1-box template with interior 4-pattern P (bbox <= 3x3).
Find ALL windows where the 4s form P in ANY of the 8 D4 orientations
(EXACT in the pattern bbox: window count == |P|, tight bbox);
draw box = bbox+-1 (clipped), fill 0 -> 1, preserve 4s. Template
self-matches harmlessly (solid box redrawn).

Useful probe results: always 23x23; pattern bbox <= 3x3; <= 9
count+tight-bbox candidate windows per grid.

GOLF VERDICT: skip. Best designs all land 31-35K vs banked 34512:
- 8-orientation dynamic-kernel corr (score kernel 2P - rect makes
  exactness ONE conv per orientation, corr <= |P| always so
  class-Max then Equal works) -> ~35K.
- count+tight-bbox candidates only (2 rect convs + 4 trim convs per
  dims class, no orientation kernels) -> ~31K IF tight-bbox implies
  orbit membership (NOT verified on hidden).
23x23 planes are 1058B each; the task needs ~25 plane ops minimum.
Banked fleet model is genuinely tight here.

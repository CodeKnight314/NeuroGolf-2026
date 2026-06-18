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

<!-- claude-derive tick55 -->
## claude-derive adoption (2026-06-17): cost 34464 → 28064 (+0.2054 pts)
CONV-PADDING MARGIN REMOVAL (new margin-removal variant). t191 is a fixed-23x23 template-match net:
Conv(t20, t50[8,1,5,5]) -> feature map t60 [1,8,27,27] f16 (11664B) + Relu t61 (11664B) = 23328B
dominant. Both Conv & ConvTranspose used `pads=[4,4,4,4]` — but a 5x5 kernel only needs pad=2 for a
"same" conv (center reaches every cell). Pad 4 = 2 extra border pixels of pure margin -> 27x27 maps.
Probed pad 4→3→2 all byte-exact 267/267; pad=1 fails (257/267, loses outer ring); pad=0 fails. pad=2
is the true minimum: feature maps shrink [1,8,27,27]→[1,8,23,23] (11664→8464B each), 34464→28064.
METHOD: for any Conv/ConvTranspose, the byte-exact-minimum pad = floor(kernel/2) for odd kernels;
larger is margin. Test by sweeping pad down and gating. (Matched encoder-decoder: reduce BOTH the
Conv and ConvTranspose pads together to keep the spatial round-trip to 23x23.)

# task102 — fill SQUARE holes with 2 (11239 -> 10268, +0.09, claude-derive, FRONTIER-UNBANKED)

FIXED 12x12, input {0,5}, output {0,2,5}. MISSING from canon. The 3 prior "dry" passes were
harness-llm/golfsearch OpenRouter-402 failures (FALSE dryness) — the rule was never actually cracked.
Rule verified 267/267.

## RULE (numpy 267/267)
Hollow shapes of color 5. An enclosed empty hole is filled with color 2 IFF the hole is a solid SQUARE
(kxk, k in 1..4 — sizes 1/2/3/4 all occur). Non-square solid rects (2x4, 4x3, 1x2) and L-shaped holes
are NOT filled. (Square-vs-rect is the discriminator, NOT rectangle-vs-irregular — verified: a 4x3
rectangular hole stays empty.)

## BUILD (10268; opset 14, all f16/uint8) — scan-free, CC-free, two-box-sum exact-square detector
- five = Slice(input ch5, 12x12); empty = 1 - five (palette is only {0,5} in-grid).
- For each k in 1..4 (box-sums anchored top-left at (r,c)):
    E_k  = Conv(empty, ones[k,k],   pads=[0,0,k-1,k-1])      == k^2   -> the kxk block is all empty
    S2_k = Conv(empty, ones[k+2,k+2], pads=[1,1,k,k])        == k^2   -> the (k+2)^2 window has EXACTLY
            k^2 empties => the kxk interior is empty AND the whole surrounding ring (incl corners) is 5
            => the hole is EXACTLY kxk (a bigger/irregular hole leaks extra empties into the ring).
    sq_k = (E_k==k^2) & (S2_k==k^2) ; fill_k = Conv(sq_k, ones[k,k], pads=[k-1,k-1,0,0]) > 0  [spread
            the top-left detection back over the kxk block].
- fill = OR_k fill_k ; outval = 5*five + 2*fill ; uint8 Pad-99 re-onehot Equal(arange(0,10)).
- NOTE: because palette is {0,5}, S2(empty)==k^2 already enforces the full 5-ring — NO separate ray
  enclosure needed (using enc for the box-sums cost +2.7K = 13006; empty-based = 10268).

## WHY ONLY +0.09 (floors near the existing net): 4 k-values x ~5 (1,1,12,12) planes (~6.3K) + setup +
## pad ~ 10.3K, and the existing 11239 net is already close. No sub-10K construction found without a
## scan-based max-square DP (which has its own cost). Banked as FRONTIER-UNBANKED — batch into a verify
## round with a bigger win rather than spend a solo round on +0.09 (cf. 302 riding r120).

## NEW primitive (findings.md r123): EXACT-SIZE-SQUARE (or solid-region) via TWO BOX-SUMS, no CC/scan.
A kxk region of mask M is an EXACT kxk solid square (not a sub-block of something larger) iff
boxsum(M,k)==k^2 AND boxsum(M,k+2 centered one out)==k^2. The first says the interior is full; the
second says NO mask leaks into the surrounding ring, so the region can't extend => it is exactly kxk.
Generalizes to exact HxW solids (boxsum(M,H,W)==HW and the (H+2)x(W+2) frame == HW). Spread a top-left
detection back over its block with Conv(det, ones[k,k], pads=[k-1,k-1,0,0]) (>0). Pure Conv, no
connected-components, no segmented scan.

## HIDDEN-SET: square holes size<=4, palette {0,5}->{0,2,5}, fixed 12x12. Principled, 267/267.

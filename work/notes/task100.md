
## r-tick EINSUM-CROP the presence reduction — 2802 → 2034 (+0.3203) [claude-derive] `scratch_task100_einsumcrop.py`
Rule: per color, bbox-area proxy = (#rows present) × (#cols present); winner = argmax over colors
(ch0/bg masked); emit a 2x2 of the winner color, Pad to 30. Grid is 10x10 but the original net did
row_pres=ReduceMax(input,ax3)→[1,10,30,1] f32 (1200B) + ReduceSum, same for cols — 2400B (86% of
cost) of full-frame planes whose rows/cols 10..29 are pure background.
FIX: replace ReduceMax-then-ReduceSum with ONE Einsum that crops to 10 rows AND sums columns:
  rowct = Einsum('ncij,pi,q->ncpq', input, E10=eye(10,30), ones1) -> [1,10,10,1] f32 (400B) = per
  (chan, cropped-row) COUNT. presence = Cast(rowct->BOOL) (nonzero, no zero-const needed) -> Cast f16
  -> ReduceSum([2,3]) = height. Same for cols 'ncij,qj,r->ncqr'. E10/ones1 shared. #present-rows is
  identical for non-bg (rows>=10 absent); ch0 height 30->10 but masked -> winner unchanged. 266/266.
GOTCHAS: net was opset 10 -> bump to 14 for Einsum, which also forces Pad to the input-pads form
(pads/value as inputs, not attrs). area=Mul(height,width) became f16 -> convert chmask init to f16
(0/1 exact) so area_masked Mul types match. ArgMax(f16) exact (areas <=100).
LEVER (generalizes einsum-crop): a ReduceMax/ReduceSum presence/count over a full 30-span when the
grid is K<30 -> fold the K-crop into a counting Einsum ('...,pi->...p' with eye(K,30)), take presence
via Cast-to-bool, sum in f16. Kills the [*,30,*] plane for a [*,K,*] one.

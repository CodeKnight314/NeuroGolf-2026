# task302 — fill hollow square 5-boxes by interior size (7796 -> 7623, +0.02, NEAR FLOOR)

266/266. `scratch_task302_boxfill.py` -> solved_onnx/task302.onnx. FIXED 12x12, input palette {0,5}.

## Rule (VERIFIED 266/266)
Hollow 5-bordered SQUARE boxes; each box's s x s interior is filled with color **5+s**:
1x1 -> 6, 2x2 -> 7, 3x3 -> 8.

## Build (7623 = 51p + 7572m)
- hole = enclosed-0 (5 in all 4 directions; 2 CumSum + 2 ReduceSum, NO flood — same as task125).
- cnt = Conv(hole, ones 3x3). s=3 box -> some cell cnt>=5; dilate (MaxPool) & hole = the 3x3 interior
  (fill8). s=2 -> cnt>=2 minus fill8 (fill7). s=1 isolated -> cnt==1 (stays 6).
- outval = 5*five + 6*hole + fill7 + 2*fill8 (the 2*fill8 done by passing fill8 TWICE to Sum). u8 Pad-99.

## NEAR FLOOR — don't reopen. Cost 7623 vs the prior 7796 is only +0.02: the 12x12 grid forces ~16
named f16 planes (288B each) + the 30x30 uint8 Pad (900B) + the f32 channel slice (576B). The
enclosure (2 CumSum) + the box-sum Conv + the s=3 dilate are all irreducible. The fat prior net was
already efficient. Recorded as a dry-level pass (gain < 0.05). Adopted only because strictly cheaper
& principled; not worth another pass.

## HIDDEN-SET: 12x12 fixed; boxes are 5-bordered SQUARES with interior side 1-3; palette {0,5} in,
{0,5,6,7,8} out. Principled (geometric), not a fit.

## r165 WIN — u8 VALUE-CHAIN (7622 -> 6758, +0.120, claude-derive). 266/266 exact.
The "NEAR FLOOR don't reopen" verdict above measured STRUCTURE (16 irreducible f16 planes), NOT
dtype. The 10-tensor value chain (v5,v6,fill8,fill7,nf8,h2,dil8,c5f,c2f,outval) is all int in [0,8]
(range_probe) -> u8-safe. `five` (CumSum/ReduceSum operand) and `hole` (Conv operand) MUST stay f16
(no u8 kernel) but feed the value arithmetic only via Mul -> add `five_u8`=Cast(five->u8),
`hole_u8`=Cast(holeb->u8) and flip the chain to u8. The float-only 5-input Sum(v5,v6,fill7,fill8,
fill8) -> 4 u8 Adds (sa/sb/sc/outval; partial sums <=8 since five XOR hole and fill7/fill8 imply
hole -> no overflow). c5f/c2f Cast to=2; dil8=MaxPool(u8 OK); Mul/Sub/Add u8 (opset14); drop outU
(outval IS u8); Pad(outval) direct (p99/pal10 already u8). `scratch_task302_u8value.py`. Net -864B
(the Sum->Add rewrite costs 3 new 144B intermediates -> 1296B convert minus 432B = 864B).
LESSON: a "near floor / don't reopen" verdict that measured STRUCTURE can still hide a clean DTYPE
win — the structural planes were irreducible, but they were f16, not u8. Re-audit floored tasks for
the value-chain dtype lever before trusting the park.

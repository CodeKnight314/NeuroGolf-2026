
## r149 opset10->14 u8 golf (claude-derive) — 1190 -> 843 (+0.345)
Net: binary (colors 0,2) 6x3 -> 9x3 pattern-predict. Dominant tensor out9x3 [1,10,9,3] f16 540B.
u8'd the WHOLE one-hot assembly + mask logic ({0,1} planes). KEPT f16 ONLY the distance chain:
d2/d3=Sub(ch1,exp) in [-1,1] NEGATIVE + d2sq/d3sq=square + s2/s3=ReduceSum (no u8 kernel); the
eq2/eq3=Less(s,half) BOOL outputs decouple the f16 chain from the u8 region. ch1/r0/r1/r2 DUAL-USE
(f16 for exp2/exp3 Sub + u8 for o-muls) -> kept f16 + added u8 sibling; r3 u8-only -> flipped.
Consts one/zero/boolmask->u8, half stays f16. 265/265 byte-exact.
OPSET CONVERSION FOOTGUNS (cost 3 rebuild iters — now in findings):
 - u8 Add/Sub/Mul need opset >= 14 (type constraint widened at 14, NOT 11).
 - Sum is FLOAT-ONLY even at opset 14 -> 2-input Sum must become Add for u8.
 - at opset >= 13 ReduceSum takes axes as an INPUT (not attribute) -> convert + add axes init.
 - opset-10 Pad (attrs pads/value) -> opset-11+ Pad(data, pads-input, cval-input); value=0 so no
   f16-binding footgun. u8 output OK (output is FREE; scorer thresholds >0).

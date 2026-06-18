# task291 — find the holed rectangle (cost 2691, was 4327, +0.47) [claude-derive]

Rule: several solid one-color rectangles, exactly one has interior holes;
output is 1x1 = that color. Verified 265/265.

Discriminator (no bbox battery needed): a solid rectangle has every occupied
row at full width, so per channel sum(rowcnt^2) == max(rowcnt)*count, and a
hole makes it strictly less (Cauchy-Schwarz-style row-width variance test).

Net (opset 14, 11 nodes, 21 params; scratch_task291_hole.py): rowcnt =
ReduceSum(input, [3]) is the only big tensor (1200B); w=ReduceMax, cnt, s2 =
sum rowcnt^2; holed = Less(s2, w*cnt) & present & nzmask; final
Pad((1,10,1,1) one-hot, pads to 30x30) named "output" = FREE placement of a
1x1 answer at (0,0).

<!-- claude-derive 2026-06-16 -->
## fp16 demote (demote_v2.py): 2691→2571 (+0.046)
Pinned-f32 island + boundary casts; byte-exact under scorer DISABLE_ALL.

## Pass [claude-derive] 2571 -> 1495 (+0.542), 265/265 — reduce-before-cast + einsum-square (tick74)
Net computed per-color row-count distribution stats to detect colors spread over >=2 rows
(t11=Less(Sx^2, max*sum) AND t12=(sum>0)). It cast the f32 reader t5=ReduceSum(input,axis3) (1,10,30,1)
to a FULL f16 plane t5_to10 (600B), then squared it (t8=Mul, another 600B full f16 plane) before
reducing. TWO levers stacked:
 (1) REDUCE-BEFORE-CAST (tick58): ran ReduceMax (t6) + ReduceSum (t7) on the f32 t5 DIRECTLY -> small
     (1,10,1,1) f32 stats; t5_to10 (600B) eliminated entirely.
 (2) Sx^2 via EINSUM 'nchw,nchw->nc' (contracts h,w) -> (1,10) f32 reshaped (1,10,1,1); the 600B full
     square plane t8 eliminated.
All stats moved f16->f32 (MORE precise; threshold i2 0.5 recreated as f32 i2_32) -> verified byte-exact
vs EXPECTED output (265/265), not vs the old f16 net. Only the f32 reader t5 (1200B) survives as floor.
scratch_task291_reduceeinsum.py. GENERAL: when a forced-f32 reader is cast to a full f16 plane that
feeds ONLY reduces + a squared-then-reduced term, push every reduction up to the f32 tensor and replace
the square-then-ReduceSum with one self-Einsum — kills BOTH full intermediate planes.

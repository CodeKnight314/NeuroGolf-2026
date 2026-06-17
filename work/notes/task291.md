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

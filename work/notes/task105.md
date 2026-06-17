
<!-- claude-derive 2026-06-16 -->
## trailing-zero Concat trim (2026-06-16): cost 7055→5599 (+0.231 pts)
out_crop_b = Concat([out0_b, ones_b, two_mask_b, zero_b×7]) where zero_b=And(ch1,ch0) of a
one-hot input = structurally always false. Trimmed Concat to 3 channels, set final Pad
c_after=7 to re-add the dead channels (pad_to_30[5]:0→7), pruned the orphaned zero_b node.
266/266 exact.

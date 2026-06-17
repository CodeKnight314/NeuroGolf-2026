# task028 — row2/row7 color -> mask-region paint (LLM-built; claude-derive value-plane)

Rule (verified 265/265 numpy + ORT): single color present in row 2 ("top") and
row 7 ("bottom") of a 10x10 grid. Paint top_mask region (fixed const, top half
nested frame) with the top color, bottom_mask region with the bottom color,
background (channel 0) elsewhere. Masks PARTITION the grid (top+bot+bg=all,
disjoint). Single color per row always; grid always 10x10.

## claude-derive WIN 4839 -> 2723 (+0.575). scratch_task028_valueplane.py
Original LLM net built THREE [1,9,10,10] bool planes (top_colors_b, bottom_
colors_b, color_channels_b = 2700B) via OR-of-two-broadcast-ANDs. Collapsed to
the V1 value domain:
  tv = ReduceMax(ReduceMax(Slice(input,row2),ax23) * colorvec[1..9])  # top color val
  bv = same for row7
  vp[1,1,10,10] f16 = top_mask*tv + bot_mask*bv                       # 200B
  inner = Equal(vp, palette[0..9][1,10,1,1]) -> [1,10,10,10] bool     # re-one-hot
  output = Pad(inner, +20/+20) bool
2700B of 9-ch planes -> one 200B value plane. inner[1,10,10,10]=1000B and the
two f32 row slices (720B) are the locked remainder.
KEY: do NOT pad the value plane before Equal — cells outside 10x10 must be
all-zero one-hot (expected pads with FALSE), but Equal(vp=0,palette) lights
channel 0. Equal at 10x10 then bool-Pad with false is mandatory.

## VEIN: LLM nets with multi-channel [1,k,H,W] one-hot/bool planes are prime
value-plane-collapse targets (the LLM didn't know the V1 trick). See findings.md.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 2723→1754 (+0.440 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Slicex2, Castx2, Wherex2, Convx1, Padx1, Equalx1
- working mem by dtype: u8:1102B, f32:128B
- dominant tensor: idx_full [1, 1, 30, 30] u8 (900B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse

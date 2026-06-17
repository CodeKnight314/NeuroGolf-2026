## F16->U8 DEMOTE (lever L): 10447->9993, +0.0444. Clean GREEN tail (demot<600, missed last tick's >=600 scan). f16 body = small ints (masks/colors), no hard-op coupling -> astype(u8)+Cast to=2, byte-identical (DISABLE_ALL exact). /tmp/u8_demote.py. See findings lever (L).

# task201 — frame + oriented blob paste (cost 10464, was 79310, +2.03) [claude-derive]

Rule: input has a frame (two vertical posts, colors A left / B right, 4s at
the four corners) and a separate two-color blob. Output (h x blobw+2) =
frame with the blob pasted between the posts, horizontally FLIPPED if
needed so each blob color faces its matching post. 266/266.

- corners/posts from ch4 first/last ArgMaxes on shared ReduceMax profiles;
  A/B via 40B dynamic-Slice color reads at (r0+1, cL/cR).
- blob bbox: nz profiles (ReduceSum minus Conv-read ch0, task184 trick)
  minus the frame's contribution (h at post cols, 2 on frame rows via the
  interval mask); Min-clip before first/last ArgMax (ArgMax rejects bool!).
- crop (1,10,5,6) fixed over-read; flip test = cross-moment compare
  momA*cntB > momB*cntA with A/B channel Gathers — GOTCHA: MASK the
  moments to the true blob extent first; the over-read window can include
  frame cells which silently bias the moments (3 arc-gen fails).
- conditional flip = index-vector Where(flip, w-1-iota clamped, iota) +
  Gather; assembly on (1,1,8,8) f16 via edge-value column vectors
  (4/A.../4 + 100 below h) and broadcast Wheres; junk over-read content is
  entirely covered by the edge Wheres + sentinels. Equal at 8x8 + free
  bool-Pad.

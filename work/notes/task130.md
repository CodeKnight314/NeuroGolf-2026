# task130 — per-block dominant color (cost 4140 -> 674, +1.82!) [claude-derive]

Rule (verified 265/265, 0 ties): fixed 9x9 -> 3x3. The 9x9 is a 3x3 array of 3x3 blocks; each block
is a near-uniform color with at most one noise cell. Output[a,b] = the DOMINANT (most-frequent)
color of block(a,b) — background 0 counts as a color, the lone odd cell (a 5) is outvoted.

## Construction (THE BIG TRICK: stay in one-hot space; never build a value plane)
- BR (3,30): BR[a,i]=1 iff i in block-row a (rows 0-8 -> 3 blocks).
- blockcount = Einsum('nkij,ai,bj->nkab', input, BR, BR) -> (1,10,3,3): per-CHANNEL per-block cell
  count, computed straight from the one-hot input.
- maxcount = ReduceMax over channels; domonehot = Equal(blockcount, maxcount) -> the one-hot
  dominant per block (unique max -> exactly one channel set; 0 ties confirmed).
- output = Pad(domonehot -> uint8, [..,27,27]) DIRECTLY to 'output' (free). Out-of-grid cells pad
  to all-zero — exactly the spec for a 3x3 result on a 30x30 frame.

cost 674 (params 98, memory 576) — only blockcount(360B)+maxcount(36B)+domu8(90B). NO 1800B Pad.

## Hidden-set assumptions
Fixed 9x9 -> 3x3; 3x3 blocks; each block has a strict-majority color (held 0 ties / 265); noise is
a minority cell. arc-gen covers colors and noise placement.

## Reusable: !!! ONE-HOT-SPACE REDUCTION !!! When OUTPUT is SMALLER than input (a pooling/reduction
to KxK), DON'T build a value plane (that forces the 1800B value-Pad). Work in the one-hot input
directly: block-pool each channel (Einsum '...kij,ai,bj->...kab'), pick per-block winner by
ReduceMax-over-channel + Equal, and Pad the (1,10,K,K) one-hot straight to 'output' (free). The
value-Pad is the dominant cost of every fixed-grid net, so eliminating it is a +1.5..+2.0 crush.
For per-block MODE use count==max; for per-block ANY/OR use count>0; for a chosen cell use a
selector Einsum. Applies to every "downscale / block-summarize / extract-grid-cell" task.
[[task304]] (Kron, the upscale companion) and [[task342]] (block selector Einsums) are siblings.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 674→543 (+0.216 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 18).
- ops: RoiAlignx1, ArgMaxx1, Equalx1, Padx1
- working mem by dtype: f32:360B, bool:90B, i64:72B
- dominant tensor: block_frac [1, 10, 3, 3] f32 (360B)
- optimization landed on: works on ~3x3 crop, Pad to 30 (output-free); reduction-based feature extraction

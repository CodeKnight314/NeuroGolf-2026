# task036 — extract the dense blob (cost 4368, was 26501, +1.80) [claude-derive]

Rule: 30x30 noise (1-2 scattered colors) + one dense blob of another color;
output = the blob's bbox crop (blob color + 0s, <=5x5). Blob = the color
with MINIMUM bbox area (noise colors span the grid). 265/265.

Standard winner-select skeleton: shared profile ArgMaxes -> per-channel
bbox areas -> ReduceMin with +1e6 absent penalty -> Equal one-hot ->
masked-sum scalars -> ONE single-channel dynamic Slice (over-read junk-free
since other colors live in other channels) -> *color -> h/w sentinels ->
Equal at 5x5 + free bool-Pad. 62 params.

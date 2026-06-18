# task036 — extract the dense blob (cost 4368, was 26501, +1.80) [claude-derive]

Rule: 30x30 noise (1-2 scattered colors) + one dense blob of another color;
output = the blob's bbox crop (blob color + 0s, <=5x5). Blob = the color
with MINIMUM bbox area (noise colors span the grid). 265/265.

Standard winner-select skeleton: shared profile ArgMaxes -> per-channel
bbox areas -> ReduceMin with +1e6 absent penalty -> Equal one-hot ->
masked-sum scalars -> ONE single-channel dynamic Slice (over-read junk-free
since other colors live in other channels) -> *color -> h/w sentinels ->
Equal at 5x5 + free bool-Pad. 62 params.

## tick83 FLOOR ANALYSIS (dry) — claude-derive
params 62, mem 4306. Dominated by TWO f32 readers: t15 (1,10,30,1)=1200B (per-color row projection) +
t16 (1,10,1,30)=1200B (per-color col projection), both ReduceMax/Sum of the f32 one-hot input → f32
reader-FLOORED (can't demote: casting after adds an f16 tensor ON TOP, worse). Rest is a tiny 5×5 working
set (t72 bool 250, t58 f32 100, argmax i64 80×4). The 2400B reader pair is irreducible at 30-length
projections (bbox needs full-grid reduction). No fold/demote lever applies. FLOORED.

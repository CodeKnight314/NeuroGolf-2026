# task285 — mirror-seed shape reflection (cost 123784, PARKED: rule SOLVED 265/265, ONNX bad ROI)

RULE (verified 265/265, ref solver work/task285_ref_solver.py):
Per-color 8-conn comps: size>=2 = root shapes; size-1 = seeds. Each
seed (color X, cell s) with a 4-adjacent cell p of a DIFFERENT nonzero
color belonging to a materialized shape (root or earlier copy):
paint reflect(shape(p)) across the s|p edge in color X (copy cell =
s + (q-p)*M, M=diag(1,-1) for horizontal d, diag(-1,1) for vertical).
BFS generations until stable. Multi-parent seeds (334) are consistent
(parents are mirror-twins). Copies never clip or overwrite nonzero.
Mined: grids up to 30x30 (NO crop), 1-3 roots (bbox <= 5x5), 2-9
seeds, chain depth <= 3, seed colors NOT unique per example (137 dups;
roots dup in 36) => per-color vectorization impossible.

ONNX assessment: needs up-to-9 individual seed extractions, each with
dynamic 9x9 window gather around parent, comp-color masking, dir-
selected flip, and dynamic stamp-back (flattened-index ScatterND with
zero-cells routed to a sentinel slot — opset-14 ScatterND has no
reduction so zeros must not scatter), x3 sequential generations.
Est >= 90-135K vs canon 123784 => gain ~0-0.5. PARKED for ROI; the
ScatterND-sentinel stamp pattern is reusable if revisited.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 113228→91831 (+0.209 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 16).
- ops: Addx168, Andx163, Castx119, Wherex83, Mulx79, Maxx66, Gatherx58, Equalx46, GreaterOrEqualx43, LessOrEqualx42
- working mem by dtype: f16:45566B, bool:25948B, i64:10632B, f32:7200B
- dominant tensor: safe_name_54 [1, 30, 30] f32 (3600B)
- optimization landed on: low-precision f16 planes; works on ~5x5 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction

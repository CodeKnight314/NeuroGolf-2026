# task380

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 728→99 (+1.995 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 16).
- ops: Einsumx1
- working mem by dtype: n/a (no value_info; f32x2 inits)
- dominant tensor: not statically shaped
- optimization landed on: Einsum/Conv value-plane collapse

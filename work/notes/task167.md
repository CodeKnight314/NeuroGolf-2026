# task167

**Rule:** Count-of-present-colors indexes a CONSTANT bank LUT -> 1x1 Conv expand -> Pad.

## f16 dtype golf (claude-derive, r157)
f32->f16 (683->467, +0.38). The Gather(bank)->Conv(W)->Pad value path is driven by the const bank (only the integer index depends on input), so f16-able independent of the f32 input. Retype bank+W inits f16; picked/expanded inherit f16; output free. NO casts. f16 (not u8): Conv.
Replica of banked net (dtype/sentinel-only, byte-exact) -> hidden-set safe.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 467→237 (+0.678 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Reshapex2, ReduceMaxx1, ReduceSumx1, Castx1, Subx1, Gatherx1, Notx1, Concatx1, Padx1
- working mem by dtype: bool:126B, f32:44B, i64:16B
- dominant tensor: ds_oh10 [1, 10, 3, 3] bool (90B)
- optimization landed on: low-precision bool planes; works on ~3x3 crop, Pad to 30 (output-free); reduction-based feature extraction

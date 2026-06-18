# task166 — fill 8s-bbox zeros with 2 (cost 5739, was 11961, +0.73) [claude-derive]

Rule: 0-cells inside the nonzero (8s) bounding box -> 2; colors always
8 base / 2 fill. 266/266.

Net (12 nodes, 39 params): m2 = Greater(Einsum("bchw,c,efhg,ijkw->bhw",
input, e0, rin4, cin4), 0.5) — one einsum folds [cell==0]*[row in
bbox]*[col in bbox]; its (1,30,30) f32 plane is the ONLY 2-D tensor.
rin/cin = Mul of two directional MaxPool running-maxes on the RAW
occupancy counts (no Greater/Cast normalization needed — the einsum
ends in a >0.5 test, and counts are >=1 inside). (1,30,30) rank-3 cond
broadcasts fine against (1,10,30,30) in the free output
Where(m2, onehot2, input).

## r-tick fold Reshape into Einsum — 5739 → 5492 (+0.044) [claude-derive] `scratch_task166_einsumshape.py`
Rule: fill background cells inside the content bounding box with color 2. t16 f32 [1,30,30] (3600B)
is the input-coupling FLOOR (full-frame bg-in-bbox mask, Einsum on f32 input; final Where needs it
at 30x30). Row/col span chains are f32-locked (feed the t16 Einsum, operands must match f32 input).
Only lever: row-count Einsum 'bchw,c->h' emitted 1-D [30] then Reshape→[1,1,30,1] (t6 120B + t7 120B
duplicate). Folded the singleton axes into the Einsum via two size-1 dummy operands:
  row: 'bchw,c,e,f->behf' -> [1,1,30,1] directly (drops t6+Reshape t7)
  col: 'bchw,c,e,f->befw' -> [1,1,1,30] directly (drops t11+Reshape t12)
GOTCHA: axis ORDER in the output subscripts must match the target shape — 'befw' for [1,1,1,30]
(w last), not 'bewf' (that gives [1,1,30,1] → 0/266). -240B, byte-identical. Sub-0.05 but banked.
The rest is floored: t16 3600 (f32 bg wall) + t17 900 (Where cond) + locked f32 span chains.

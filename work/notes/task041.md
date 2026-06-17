# task041 — V-shape span-fill, value-plane rebuild (10680 -> 9725, +0.094) [claude-derive, was team-merge]
Rule (266/266): per row, fill between leftmost & rightmost cell of EACH color (V-interior fill);
94/2660 rows have 2+ colors so per-color separation is REQUIRED (no single-channel collapse).
Net kept 9 f32 one-hot channels via Slice(input)->(1,9,10,10) f32 = 3600B (input-coupling floor).
REBUILD (scratch_task041_valueplane.py): Einsum('nchw,c,Hh,Ww->nHW') value-plane crop+collapse ->
(1,1,10,10) f32 (400B) -> Equal(V,[1..9]) re-onehot -> Cast u8 (1,9,10,10), fed to the existing
ArgMax(lo)/ArgMax-last(hi)/ReduceMax span-fill chain unchanged. 3600B f32 -> 400 f32 + 900 bool +
900 u8 + ~310 eye/cvec params. 266/266 exact.

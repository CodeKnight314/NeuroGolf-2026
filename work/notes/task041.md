# task041 — V-shape span-fill, value-plane rebuild (10680 -> 9725, +0.094) [claude-derive, was team-merge]
Rule (266/266): per row, fill between leftmost & rightmost cell of EACH color (V-interior fill);
94/2660 rows have 2+ colors so per-color separation is REQUIRED (no single-channel collapse).
Net kept 9 f32 one-hot channels via Slice(input)->(1,9,10,10) f32 = 3600B (input-coupling floor).
REBUILD (scratch_task041_valueplane.py): Einsum('nchw,c,Hh,Ww->nHW') value-plane crop+collapse ->
(1,1,10,10) f32 (400B) -> Equal(V,[1..9]) re-onehot -> Cast u8 (1,9,10,10), fed to the existing
ArgMax(lo)/ArgMax-last(hi)/ReduceMax span-fill chain unchanged. 3600B f32 -> 400 f32 + 900 bool +
900 u8 + ~310 eye/cvec params. 266/266 exact.

## Pass (claude-derive) 9724 -> 9320, +0.0424 [scratch_task041_dropreshape.py]
tick86 DROP-UNIT-CHANNEL. V4=Reshape(Vhw,[1,1,10,10]) only added a channel axis before
Equal(V4, pal9 (1,9,1,1)). ONNX Equal left-pads broadcasting, so Equal(Vhw (1,10,10), pal9
(1,9,1,1)) -> (1,9,10,10) directly. Dropped the Reshape node + V4 plane (400B) + vp_shape init.
Remaining floor: 6 (1,9,10,10) planes (oh_b/oh_u8/ge/le/span/span_u8) are channel-locked
(94/2660 rows multi-color -> 9 chans required); oh_u8/span_u8 casts needed (ORT 1.23.2 rejects
bool ArgMax/ReduceMax, verified). lo64/hi64 i64 forced by ArgMax. t41 now near floor.

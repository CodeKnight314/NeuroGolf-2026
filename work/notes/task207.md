# task207

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 1811→928 (+0.669 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx8, Equalx6, Orx6, Slicex4, Convx4, Andx4, ReduceSumx4, LessOrEqualx3, Wherex3, Minx2
- working mem by dtype: f32:704B, bool:103B, f16:44B, u8:28B
- dominant tensor: quad3_oh [1, 10, 2, 2] f32 (160B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction

<!-- claude-derive tick52 -->
## claude-derive adoption (2026-06-17): cost 834 → 390 (+0.7601 pts)
EINSUM-CROP collapse. quad0 already used a single Einsum `'ncHW,kc,hH,wW->nkhw'`
(input, cf207_w[1,10]=[0..9], eye_h[2,30], eye_w[2,30]) to crop AND value-collapse straight to
[1,1,2,2] f32 — never materializing an f32 one-hot quadrant. quads 1/2/3 used `Slice → Conv`,
which materializes f32 one-hot `[1,10,2,2]` (160B each = **480B**, the dominant mem). Converted
all three to the same Einsum: `eye_01` (=cf207_eye, rows {0,1}) + new `eye_34` (rows {3,4});
q0=(01,01) q1=(01,34) q2=(34,01) q3=(34,34). Dropped the three 160B f32 one-hots; +60 params
for eye_34. 265/265 byte-exact.

LEVER (generalizes): when a net Slices the f32 input one-hot into a sub-grid then Conv/Einsum-
reduces it to a value plane, **fuse the crop into the value Einsum** via per-axis selector eyes
`eye[K,30]` — `Einsum('ncHW,kc,hH,wW->nkhw', input, ramp[1,10], eye_h, eye_w)` emits the
[1,1,K,K] value plane directly and never pays for the f32 one-hot crop. Axis-cropping cousin of
the tick36 full-span Einsum-selector.

# task148 — flood/fill (cost 22029, opset 10, 110 nodes). DRY x4.

## 2026-06-14 collapse attempt — BYTE-EXACT BUT NET-NEGATIVE (do NOT retry the tail collapse)
The tail looked like a textbook one-hot-output collapse: v171 = Concat([v170, v1, v52__h16,
v1, v53__h16, v1, v1, v1, v169, v1], axis=1) [1,10,24,12] f16 = 5760 -> Pad -> output. v1 is
an all-zero const (output uses only colours {0,2,4,8}); v170/v52/v53/v169 are f16 {0,1} masks
(valid one-hot). Collapsed the tail to vraw=2*v52+4*v53+8*v169 / anyc=Σ4 / vsent=Where(anyc>0,
vraw,99) / Cast u8 / Pad(200) / Equal([0..9]). Verified **266/266 byte-exact** (opset bumped
10->11, the 12 internal f16 Pads converted attr->input form by hand — needed because opset-10
Pad has no u8 kernel & opset-10 Equal no f16).

BUT cost ROSE 22029 -> 23061. **The value-plane reconstruction (m2,m4,m8,vraw,anyc,vsent =
~6 [1,1,24,12] f16 intermediates @576 + vu8 288 + vpad 900 ≈ 5-6.6K) costs about the SAME as
the single Concat tensor it replaced (5760).** GENERIC RULE (-> findings): collapse EV ≈
(one-hot bytes) − (value-plane reconstruction bytes). It only pays big when the one-hot is
LARGE (≥9-18K, e.g. [1,10,30,30]) AND cheaply reconstructable; a SMALL one-hot ([1,10,24,12]
here) assembled from several SEPARATE channels reconstructs at ~its own size => no win.

## Where the real cost is: 22029 is dominated by ~16K of OTHER intermediates — the FLOOD
planes (28 Where, 15 ReduceSum, 13 Pad, 2 Conv). To golf task148 you must attack the flood
itself (u8-flood lever? f32->f16? audit whether flood planes are integer-valued), NOT the tail.
That's a much bigger/riskier rebuild — left for a dedicated pass. The tail is floored.

## DTYPE PROBE CONFIRMED this tick (ort 1.23.2): opset-10 Pad has NO u8 kernel (data must be
float); opset-10 Equal has NO float/f16 kernel (only int/u8/bool). So a value-plane+Equal
collapse ALWAYS needs opset>=11 (u8 Pad + u8 Equal both land at 11). onnx version_converter
10->11 is BUGGY for f16 Pad (binds a f32 value to f16 data -> ORT type error); convert the
Pads by hand (value init dtype = data dtype).

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 22029→14219 (+0.438 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Andx14, Wherex12, Castx8, Greaterx8, ReduceMaxx8, Equalx5, Lessx4, Notx3, Slicex2, Addx2
- working mem by dtype: u8:5168B, bool:5019B, f32:3600B, i32:304B
- dominant tensor: lab_f [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction

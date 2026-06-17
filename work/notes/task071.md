# task071 — window-occluded shape restore (SOLVED r39: 72044 -> 16537, +1.47)
Input {0, shapeColor, windowColor} (colors vary; 16x16 always). A solid
window rect occludes part of a shape; output removes the window and
restores the occluded shape cells.

RULE (265/265): window channel = the SOLID-RECT one (bbox area == cell
count). The shape is mirror-symmetric about its OWN vertical or
horizontal axis (half-integer positions a2/2). Axis found from visible
cells alone: mirror(visible S) must avoid B = ~S & ~W (consistency);
tie-break = max |mirror & W| coverage, v before h, ascending a2
(identity axes have coverage 0 so drop out). Output = S | mirror(S) —
W not needed for the fill since validity forces mirror\S subset W.
(bbox-mirror about the COMBINED bbox was the earlier 55/265 reject —
the axis is the shape's own, not the bbox center.)

ONNX (16537 = 615p + 15922m, opset 14, 16-canvas like task065's 15):
- detection: solid <=> ReduceSum(rocc)*ReduceSum(cocc) == cnt, per
  channel at (1,10,1,1); winf/shpf (10,) float selectors.
- S16/W16 via eye-einsum "ih,bchw,jw,c,x->bxij" with E16=eye(16,30).
- CONV AS ANTI-DIAG CORRELATOR: antidiag(S^T X)[a2] (k+c=a2 is a
  CONVOLUTION) = Conv(X, flip_w(S), pads=[0,15,0,15]) -> (1,1,1,31);
  rows variant flips/pads on H. flip via Gather(rev16).
- B-plane ELIMINATED: Dv = Tv - conv(S,fS) - conv(W,fS), where
  Tv = Conv(colsum, ones16) sliding-window sum (colsum via einsum
  "bchw,c,jw,x,y->bxyj" directly from input, (1,1,1,16)).
- valid = Dv < 0.5; cov = Where(valid, Cv, -1); Concat v|h (62,);
  ArgMax (first-max = numpy-stable order).
- dynamic mirror: idx = a2 - iota, OOR -> slot 16; ridx/cidx swapped
  by orientation Where on (16,) vectors; double Gather on zero-padded
  17x17 f16. M = Greater(S16h + mir, 0.5).
- finish: colors+1 palette. V16 = Where(Mb, shapecolor+1, ing01);
  Pad 16->30; Equal vs pal1. ing from occupancy gathers (16-slice).
Runtime-weight Conv (both X and W computed tensors) works fine on ORT
CPU f32. Scratch: scratch_task071_mirror.py.

Hidden-set assumption: grids <= 16 (all 265 are 16x16); >16 breaks.

## r168 WIN — u8 VALUE-TAIL + MASK-CHAIN (16537 → 13795, +0.1813, claude-derive). 265/265 exact.
`scratch_task071_u8tail.py`. WALL task; dtype-only replica => function-preserving, wall-risk N/A.
Template/shape matcher: the float-locked CORE (6 Conv, 5 Einsum, ArgMax, the f32 correlation
planes t51..t67) stays f32/f16 — it produces ONLY bool selectors (t89, t96) + f32 scores that
feed Less->bool. TWO structurally small-int chains hang off it and go u8:
- VALUE TAIL (colors 0..10): t100=Cast(t99 in[2,10]); t97=Where(t96,i11=1,i10=0); t101=
  Where(t89,t100,t97) in[1,10]; t102=Pad(t101, default 0) in[0,10]; output=Equal(t102, i18
  palette[1..10]). Pad-0 cells match no palette entry = out-of-grid (all-zero one-hot). The
  1800B t102 -> 900B is the big win.
- MASK CHAIN ({0,1}/{0,2}): t84=Cast(t45 Einsum value plane in{0,1}); t85=Pad; t86/t87=Gather
  (reindex); t88=Add(t84,t87) in{0,2}; t89=Greater(t88,0.5)->bool.
RECIPE (opset14, no migration): retype value_info t84..t88/t97/t100/t101/t102 -> u8; flip
Cast(t45)->t84 and Cast(t99)->t100 to=UINT8 (f32->u8 of non-neg int = exact); consts (all
single-use) i10->u8 0, i11->u8 1, i18->u8[1..10], **i12 0.5->u8 0** (integer-equivalent
threshold: Greater(int t88, 0.5) == Greater(t88, 0)). t45 STAYS f32 (multi-use: Conv t53/t55 +
Gather t47/t48). Save 2742B.
STRUCTURAL hidden-safety: one-hot input => t45/t84..t87 are {0,1} indicators; i1=[0..9] colors,
i2=i3=1 integer => t98/t99/t100/t101 exact color values 0..10; all <=255, non-neg (no Cast-
saturation risk). Holds on ANY input. range_probe confirmed all u8safe int.
FLOOR NOTE: remaining f32 mass = t28/t29 [1,10,30,1]/[1,10,1,30] per-channel ReduceMax profiles
(input-coupling LOCKED) + t48/t45 Einsum/Conv planes (float-locked, feed Conv/Gather). Net now
near dtype floor for the value+mask side.

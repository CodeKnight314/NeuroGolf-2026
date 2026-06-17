# task341 — bridge between rects (cost 4035, was 8984, +0.80) [claude-derive]

Rule: two solid rectangles (any colors) on an always-10x10 grid; output adds
an 8-rect bridging the gap: full gap extent x (intersection of the two
perpendicular spans, ERODED by 1 each side). 266/266.

Orientation-agnostic decomposition — no bbox math, no per-rect anything:
- between-ness: mv = U & D & empty, with U/D = inclusive directional running
  maxes of occ (= 1 - ch0) via asymmetric-pad MaxPools (kernel (K,1),
  pads K-1 on one side). Span intersection is AUTOMATIC: a column has
  occ-above AND occ-below of an empty cell iff both rects cover it. mh
  symmetric; in the perpendicular arrangement the mask is empty on its own.
- erosion by 1 each side: Greater(Conv(m, ones 1x3, pads 1), 2.5).
- bridge = bv | bh -> bool-Pad -> free Where(bridge, 8-onehot, input).
35 params.

## r167 WIN — u8 MASK-CHAIN w/ Conv boundary (4035 -> 3435, +0.161, claude-derive). 266/266 exact.
`scratch_task341_u8value.py`. Output is Where(t25,i8,input) (assembled directly, no value plane).
The {0,1} dilation MASK chain is u8-able EXCEPT the two Conv inputs t17/t19 (Conv has no u8 kernel).
Convert t10-t16,t18 + t17,t19 -> u8; i3(Sub const,=1)->u8; flip Cast(t9->t10)->UINT8; INSERT
t17f=Cast(t17->f16), t19f=Cast(t19->f16) and rewire the two Convs to read the f16 copies. u8
Sub/Mul/MaxPool (opset14). The 2 boundary casts cost ~400B f16 (offset by t17/t19 going u8) -> net
-600B of the 800B the 8 masks save. The Conv (1x3 box-sum -> Greater(2.5) = "3 consecutive ones")
stays f16; a u8 Slice+And rewrite would avoid the casts (+~0.06 more) but adds off-by-one risk -
NOT taken. Hidden-safe. LESSON: a Conv ON the mask side (feeding Greater->bool) is golfable via a
boundary Cast(->f16) just before it, keeping the rest of the mask chain u8.

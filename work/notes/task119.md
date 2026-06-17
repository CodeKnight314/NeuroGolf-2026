# task119 — 45° billiard / one-bounce ray (BUILT claude-derive, 15195 -> 9372, +0.48)

FIXED 12x12, colors {0,2,8}. Rule VERIFIED 266/266 (tmp/dryrun119d.py). Built
scratch_task119_billiard.py -> /tmp/ng/task119_billiard.onnx, solved_onnx/task119.onnx.

## RULE (numpy 266/266)
A color-8 diagonal ball-segment (2-3 cells, occasionally a 3-cell ARROW that is NOT collinear)
+ a solid color-2 wall band (full-width row-band OR full-height col-band, near an edge). Output =
input PLUS a color-3 trajectory: from the ball travel at 45° along its segment diagonal; if heading
TOWARD the wall, reflect ONCE (vertical wall flips the col component, horizontal flips the row),
continue to the grid edge. 0 OR 1 bounce (the ball can head AWAY from the wall -> 0 bounces; ex226).
3 never overwrites 8s or the 2-wall.

## THE MINIMAL CLOSED FORM (the whole win — V5, all forward-gating dropped, still 266/266)
    path3 = (on1 | (on2 & hasBounce)) & bg
- on1 = the 45° diagonal THROUGH THE 8s. Family (r-c vs r+c) from LEXICOGRAPHIC ENDPOINTS, not
  "all-collinear": key=16*R+C, a=argmin key over e8, b=argmax key. dc0=sign(cb-ca); DM(r-c) family
  iff dc0>0 else DP(r+c). k1 = family-value at a. (The arrow ex226 is non-collinear; lex-endpoints
  a=(1,1),b=(2,2) still pick the right DM=0 diagonal — the third cell (2,0) is ignored.)
- on2 = the REFLECTED diagonal (the OTHER family) through the bounce cell, but its constant k2 is
  computed ALGEBRAICALLY from the wall face + k1 — NO bounce-cell search, NO travel-parameter plane:
    vertical wall:   k2 = isMinus ? k1 + 2*cface : k1 - 2*cface   (cface = ddc>0 ? wc0-1 : wc1+1)
    horizontal wall: k2 = 2*rface - k1                            (rface = ddr>0 ? wr0-1 : wr1+1)
  (derivation: B is on line1 at the wall's near face; substitute into the other family.)
- hasBounce = scalar "heading points toward wall" test (NOT a ray-trace): because the wall is a
  FULL-WIDTH/HEIGHT band, any 45° ray aimed at its side is guaranteed to hit it. So
    hb = vert ? (sign(wcenter_col - ctip)==ddc) : (sign(wcenter_row - rtip)==ddr).
- tip & direction: a=lex-min 8, b=lex-max 8, dr0=+1 always. useB = (b+step in-grid). tip/dd =
  useB ? (b, +step) : (a, -step), step=(1,dc0). (the "forward-openness from b" test of solve119.)
- bg = neither 8 nor 2. The full-line | full-line works because bg (8s + wall block the wrong-side
  extensions) prunes the 2 spurious rays of the X down to the V — verified, not assumed (V1..V5 all
  266/266 in tmp/dryrun119c.py; V5 is just the cheapest that survives).

## WHY CHEAP (9372 = 1158p + 8214m): N=12 so every plane is tiny (288B f16 / 144B bool). Only 2-D
planes: 2 f32 crops (1152, the entry fee), e8/e2, 5 endpoint-key-mask planes, imCC+A1+A2 (one
shared Mul(2*isMinus,CC) builds BOTH families: A1=DP-imCC, A2=DM+imCC), occ, p3, and the value tail
v8/v2/v3/Vp1. Wall bounds are 1-D PROFILES (24B). Everything geometric is SCALAR (1,1,1,1)=2B:
endpoints via Floor(k/16) & k-16*r (key=16R+C makes /16 EXACT in f16, unlike /12), k2/hb/faces all
scalar arithmetic. Tail: uint8 Pad to 30 (900) + Equal palette.

## FOOTGUN that mattered: do NOT offset key by BIG inside a const (key-BIG in f16 rounds to step-16
and destroys the small key differences). Mask as Mul(e8,key)+(1-e8)*BIG at RUNTIME so the key stays
small (exact) on the 8-cells and only the discarded non-8 cells get BIG.

## HIDDEN-SET ASSUMPTIONS: one 8-segment (2-3 cells, possibly an arrow) + one solid 2-band spanning
the full grid width or height; 45° only; tip outside the band (so sign(center-tip)!=0). Principled
(geometry, no fit); 119 is NOT a WALL task. All 266 local conform.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 8823→8378 (+0.052 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 17).
- ops: Mulx19, Wherex17, Subx17, Addx16, Castx14, ReduceMaxx8, Equalx8, Slicex5, ReduceSumx4, Modx4
- working mem by dtype: f16:4078B, bool:2151B, f32:2064B
- dominant tensor: path_30 [1, 1, 30, 30] bool (900B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; reduction-based feature extraction

# task199 — chevron fall v3 (cost 3320, was 4552, +0.31) [claude-derive]

Rule (266/266): single cell (r,c,v); output = 4s at every in-grid cell
with row <= r and col parity == c's; v moves to (r+1,c). Sizes 3..15
square; v never 0 or 4 (checked — the design relies on it).

Build (scratch_task199_greater.py, opset 14): output = ONE broadcast
Greater(A (1,10,30,1), B (1,10,1,30)).
- A = einsum("xi,xc,y,z->yciz", S3 (3,30), C3 (3,10)) — S3 stacks the
  per-channel ROW codes (ch0/ch4/chv), C3 = [oh0, oh4, onehot(v)]
  channel selectors (chv dynamic). Same for B with COL codes. Dummy
  (1,) operands mint both size-1 output axes.
- code tables pre-shifted +9 so unselected channels (A=0 from the
  selector sum) never fire (all B >= 8.5):
  rows: ch0 9/10/11/0 (<=r / r+1 / r+2..H-1 / >=H), ch4 10/8, chv 10/0
  cols: ch0 10.5/9.5/8.5/20 (==c / par / mis / >=W), ch4 9/11, chv 9/20
  Multi-region channels (here ch0: chevron-complement + cell-row gap +
  full rows below) fit ONE compare because the regions are a monotone
  staircase in (row code, col code).
- GOTCHA: my n() helper defaults vinfo dtype to f32 — einsum/Concat
  nodes carrying f16 MUST pass F16 explicitly or ORT fails at LOAD with
  "Type tensor(float) ... expected tensor(float16)".

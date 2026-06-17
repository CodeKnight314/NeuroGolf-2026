# task237 — dot hooks right-then-down (cost 5146, was 9691, +0.63) [claude-derive]

Rule: each dot (<=1/row) paints rightward to the last grid column, then
down that column; lower dots overwrite. 266/266.

v2: output = ONE broadcast Greater(A (1,10,30,1), B (1,10,1,30)) — free,
no 2-D planes at all. Per-row colors (unlike 295's single global val):
  ch==V(r): A = -thr(r)+0.5, B = -c -> lit iff c >= thr(r)
  ch0:      A = +thr(r),     B = +c -> lit iff c < thr(r)
  others:   A = NaN via chm = Equal(chiota, V4) Where
  cols >= W: B = NaN; rows >= H: thr = NaN poisons every branch.
thr(r) = dotcol on dot rows, W-1 below a dot, 99 above all dots.
V(r) = vrow[lastdot(r)+1] (0-padded Gather); lastdot = MaxPool running
max of Where(dot, r, -1). Row reads via Einsums ("bchw,c->h",
"bchw,c,w->h" for the iota-weighted dot column).

GOTCHA (cost me a debug round): the GE-side bias is +0.5, i.e.
A = 0.5 - thr (NOT -thr - 0.5): -thr+0.5 > -c <=> c >= thr. Off-by-one
flips the entire staircase edge.

## v3 (r37): 5146 -> 3792 (+0.31)
- B = Mul(sgn (1,10,1,1) const, colN) with the col NaN-Where folded
  BEFORE the Mul at (1,1,1,30) — kills v2's runtime const-Mul (600B)
  AND the (1,10,1,30) Where (600B). Same 295-style fold.
- thr/lastdot chain all f16 4-D (MaxPool f16 fine), color table f16
  (31,), bool reshape of dotb instead of float reshapes.
- occupancy via ReduceMax axes-ATTRIBUTE keepdims=1 — no reshapes.

## r145 (claude-derive) u8 AUDIT -> DRY (scanner false-positive, NaN-locked)
scan_dtype.py ranked 237 +0.417 but that COUNTS the 3 big f16 planes t42/t43/t46 ([1,10,30,1]
600B each = 1800B) as recoverable. range_probe shows they carry NaN: the net uses i14=nan as a
Where else-sentinel (t39/t42/t45) and i6=[1,-1,-1..]/i11=-1 negatives; output=Greater(t43,t46)
relies on Greater(NaN,x)=False (always-false) as the background marker. A finite u8/f16 sentinel
can't reproduce always-false Greater -> the NaN branch is genuinely FLOAT-LOCKED, not dtype-golfable.
The truly u8-able tensors (t18/t19/t23/t24/t29/t30/t34/t36/t37/t38) are ALL tiny ([1,1,30,1]=60B
or [11]/[1] scalars) -> realizable win ~+0.08 only, not worth a standalone bank slot. FLOORED for
dtype. LESSON: scan_dtype.py over-counts NaN/negative-poisoned f16 planes; ALWAYS range_probe the
big planes (NaN/neg => locked) before trusting the scanner's EV.

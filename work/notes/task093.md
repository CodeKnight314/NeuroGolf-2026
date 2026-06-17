# task093 — band grows by marker COUNT (bar-chart) (12985 -> 8119, +0.47, claude-derive)

265/265. `scratch_task093_profile.py` -> solved_onnx/task093.onnx. All grids 14x14 -> N=14.
REOPENED a task my own prior note dismissed as "PLANE-HEAVY, marginal" — it is NOT: the growth is
a 1-D PROFILE and the output is monochromatic. (Prior build scratch_task093_growbar.py @12985.)

## Rule (numpy 265/265, tmp/probe093.py)
A thick strip of 5s spans the full grid, HORIZONTAL or VERTICAL (132/133 split, never both — 0
ambiguous). Markers (any non-5 nonzero color) sit on each side. In each perpendicular line (column
for an H-band, row for a V-band), the band extends outward by the COUNT of markers on that side.
Markers removed. OUTPUT COLORS ARE ONLY {0,5} (monochromatic band).

## THE WIN — 1-D profile, not a 2-D plane (the prior build floored ~13K by building 2-D planes)
For an H-band on rows [bt..bb] (full width): per column c,
  T(c) = bt - cntAbove(c),  B(c) = bb + cntBelow(c)
  cntAbove(c)=#markers in col c with r<bt; cntBelow(c)=#markers with r>bb (= totMark(c)-cntAbove).
  out(r,c) = (ridx[r] >= T[c]) & (ridx[r] <= B[c])     <- ONE broadcast of ridx(14,1) vs T,B(1,14).
T, B, the counts are all (1,14) PROFILES (28B), not planes. The only full (14,14) planes are the
value plane, the band/marker masks (need a reduce), and the output mask. bt/bb via ReduceMin/Max of
(ridx*rAll + BIG*(1-rAll)) / (ridx*rAll).

ORIENTATION handled ONCE via TRANSPOSE-UNIFIED (task390 primitive): isH = exists a full-5 row in
Vin (rows-only test: a V-band has NO full-5 row -> isHsum=0). Pwork = isH? Vin : Vin^T (always an
H-band) -> run H-logic once -> un-normalize the output mask by isH? outW : outW^T.

## ONNX (8119 = 896p + 7223m; opset 14) — dtype golf on the value path
- value plane Vin in UINT8 (colors 0-9 fit): einsum crop (1,14,14)f32 -> Cast u8 -> Reshape (1,1,14,14).
  Both selects (Pwork orientation + output un-normalize) are uint8 (196B planes not 392 f16).
- counts/profiles in f16 (anything fed to ReduceSum must be f16 — u8 ReduceSum has no ORT kernel).
- cntAbove fused via Einsum('nxra,nxrc->nxac', abovef, markf) so the (14,14) product is never named.
- markers via bool And(nz, Not(eq5)) then ONE Cast to f16.
- monochrome output: valU = maskU*5 (band=5,bg=0), sentinel-99 Pad to (1,1,30,30) u8, Equal(arange
  (0,10)) -> free bool output (ch0=in-grid bg, ch5=band, off-grid 99 matches nothing). Sentinel (not
  value+1) because color 0 is a REAL background here.
Irreducible floor: padded 900 (30x30 u8 exit) + Vin3 784 (f32 crop entry) + 3 f16 (14,14) summands.

## REUSABLE (findings.md r116): GROW-A-BAND-BY-COUNT as a 1-D extent profile. Any "band/line extends
by a per-line count/measure" rule -> compute the two extent profiles T(c),B(c) (1-D, 28B) and emit
out=(idx>=T)&(idx<=B) in ONE broadcast. Don't build a 2-D accumulation plane. Orientation via
transpose-unified (one logic path). META: my own "plane-heavy/marginal" park verdict was WRONG —
re-checked and the accumulation was secretly 1-D. Re-audit "plane-heavy" parks for a profile collapse.

## HIDDEN-SET ASSUMPTIONS: grids exactly 14x14 (all 265 local; matches the prior banked net's N=14);
exactly one of full-5-row / full-5-col (never both/neither — 0 ambiguous local); band spans full
grid; markers are non-5 nonzero; output is only {0,5}. Principled (geometric, no fit). NOT a WALL task.

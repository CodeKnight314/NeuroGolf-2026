# task348 — upward cone from a 7-line tip (cost 7207 -> 4207, +0.54) [claude-derive]

Rule (verified 265/265): input is a vertical 7-line (a single column, top portion). Output = a
triangle/cone expanding UPWARD from the line's BOTTOM tip: cell (r,c) is in the cone iff
|c-center| <= tip_row - r; its color = 7 if |c-center| is EVEN else 8; everything else 0. Grids <= 10.
(The original 7-line = the cone's center column, preserved since |c-center|=0 -> even -> 7.)

## Construction (value space)
- V/IG planes (1,N,N), N=10. e7=(V==7). center col & tip row from the single 7-column:
  `center=ReduceMax(iotac * ReduceMax(e7,rows))`, `tip=ReduceMax(iotar * ReduceMax(e7,cols))`
  (iota*has picks the index; single line so max=that index).
- `d=|iotac-center|` (1,1,N); `inrow=tip-iotar` (1,N,1); `tri = (d<=inrow)` (1,N,N) — dcol>=0 auto-
  excludes r>tip (inrow<0).
- parity color: `d2 = d - 2*Floor(d/2)` (0/1); `color = 7 + d2` (7 even, 8 odd).
- `Vout = tri*color`; `Vp1=(Vout+1)*IG` (kill out-of-grid); Cast uint8, Pad N->30, Equal vs [1..10].

cost 4207 (params 366, mem 3844): ~10 (1,N,N) f16 planes + the 900B pad. Clean +0.54.

## Reusable: PARITY-COLORED DISTANCE CONE. A nested/alternating triangle from a seed line = a
broadcast `(d <= inrow)` region test (d=|col-center| as (1,1,N), inrow as (1,N,1)) times a
parity color `7 + (d - 2*Floor(d/2))`. The `d - 2*Floor(d/2)` idiom is the ONNX way to get x%2
(no Mod op needed) — generalizes to any period-k stripe via `x - k*Floor(x/k)`. Center/tip indices
come from `ReduceMax(iota * has)` on a single-line marker.

## Hidden-set assumptions
Single vertical 7-line, cone opens upward from the bottom tip, 7/8 parity alternation, grids <=10
(held 265/265). A horizontal line or downward cone would need the transposed/flipped construction.

## tick86 DROP-UNIT-CHANNEL (claude-derive) — 4110 -> 4004, +0.0261. 265/265.
Net runs ALL logic in 3D (1,10,10); only reshaped to (1,1,10,10) to feed the tail Pad. Cast(Vp1 f16
-> Vp1_ch u8) -> Reshape -> Vu was a pure middleman. Cast Vp1 straight to 3D Vu (u8), drop Reshape,
Pad in 3D (pad30_3d=[0,0,0,0,20,20]) -> (1,30,30), Equal(palp1 (1,10,1,1)) broadcasts -> (1,10,30,30).
Eliminated Vp1_ch (1,10,10) u8 = 100B.

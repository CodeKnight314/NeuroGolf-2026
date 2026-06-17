# task232 — alternating colour/5 rightward rays from dots

**DONE: 29497 → 12630 (+0.85, claude-derive, r73). 266/266 exact.**
Build `scratch_task232_altray.py`. Crop N=16 (covers the 14-cap).

## Rule (numpy-verified 266/266, palette {0,2,3,6,8}, one dot per row)
Each coloured dot emits a horizontal ray to the RIGHT on its own row,
from the dot to the right grid edge, alternating colours:
`[dot-colour, 5, dot-colour, 5, ...]` (offset 0 = dot-colour). Rows
without a dot stay empty. (0/266 examples have >1 dot in a row.)

## ONNX construction
Value plane `V = Conv(input, arange1..10)` (dot colour c → c+1, the "5"
→ 6). `dot = V>1.5` (in-grid non-bg).
- `rowhas = ReduceMax(dot, axis1)`; `dotcol = ArgMax(dot, axis1)` (first
  dot col, int64); `dcolor = ReduceMax(V·dot, axis1)` (the dot's V value,
  exact since one dot/row).
- `reach = (iota_c ≥ dotcol) & rowhas & in-grid`.
- alternation parity via **int64 Mod**: `even = Equal(Mod(iota_c,2),
  Mod(dotcol,2))` (broadcast (1,N) vs (N,1) → (N,N)).
- value: `Where(reach, Where(even, dcolor, 6), in-grid?1:0)`. Pad 16→30,
  `Equal(V,[1..10]) → output`.
Cheap (~12.6K) because the whole task is one ArgMax + one Mod-parity
compare + two Wheres on a 16×16 plane.

## Hidden-set assumptions
- One dot per row; ray always goes right to the grid edge. Dots are
  colours {2,3,6,8} (none is 5; the inserted colour is always 5).
- Grid max-dim caps at 14 (smooth dist 7→14); N=16 crop covers it +2.

Build: `scratch_task232_altray.py`.

## r203 WIN — CROP-FRONT the 1x1-Conv value plane (12500 -> 9374, +0.2878) [claude-derive]
`scratch_task232_cropfront.py` (surgical edit of work/best). V4 = Conv1x1(input, wconv=[1..10])
= the value+1 plane, materialized at [1,1,30,30] f32 (3600B, dominant cost) whose SOLE consumer
is Slice to the static [0:16,0:16] frame. Folded channel-weighted-sum + spatial-crop into ONE
einsum (lever N-EXT, same as t357):
  eg = Einsum('nchw,c,hp,wq->npq', input, wconv10=[1..10], crop16, crop16)   # crop16=eye(30,16) SHARED
  eg_h = Cast(eg, f16); V = Reshape(eg_h, [16,16])   # rewired the existing Reshape input -> eg_h
Byte-identical (16x16 frame already committed by the Slice csN=[16,16]; out-of-frame input=0).
Removed Conv(V4)+Slice(VN)+Cast(VNf); dropped unused inits wconv/cs0/csN/cax23; added crop16
(480p)+wconv10(10p). Net -3600B mem +474p. Downstream (dot/ArgMax/Mod-parity/Where/Pad) UNTOUCHED.
Function-preserving -> hidden-safe. See findings r203. Floored now (16x16 ray chain + Pad output).

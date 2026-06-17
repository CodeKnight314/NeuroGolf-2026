## REFRAME+U8 (lever J+L): 4022->3490, +0.1419. Value-guard blocker was neg1=-1 (Where-else sentinel -1), a PURE out-of-grid sentinel only Equal'd vs palette -> reframe -1 to +100 (also not-in-palette, byte-identical output) lifts the <0 guard, then f16->u8 demote. DISABLE_ALL exact. Function-preserving twice over (sentinel invisible to output + dtype-only) => hidden-safe. /tmp/reframe_demote.py <N> <old> <sentinel-init>. See findings lever (L) reframe ext.

# task297 — vertical periodic tiling of a header row below a bar

**DONE: 9171 → 4022 (+0.82, claude-derive, r78-pending). 265/265 exact.**
Build `scratch_task297_tilehdr.py`. Variable size up to 14×6. (Phantom-dry.)

## Rule (numpy-verified 265/265)
Row 0 is a W-colour **header** (full grid width, all nonzero); row 1 is a solid
colour-**5 bar**. Below the bar, row `(2+k)` is filled **uniformly** with
`header[k mod W]` — the horizontal header sequence is "rotated" into a vertical
stack of uniform rows, repeating with period W (the grid width). Rows 0,1 unchanged.
Bar is ALWAYS row 1, bar colour always 5, header always row 0 full-width.

## ONNX construction (Einsum-crop 14×7 + Mod/Gather periodic tile — 4022)
KEY: rows below the bar are BLANK (value 0) in the input but are still **in-grid** —
a value-0 cell has channel-0 set in the one-hot, distinguishing it from true padding
(all-channels-0). So the in-grid footprint is recoverable as a presence plane.
- Two Einsum-crops to 14×7: V (weights `arange(0,10)`) = value plane; G (weights
  `ones(10)`) = per-cell **channel-count** = 1 in-grid (incl. value-0), 0 padding.
  Non-square crop (14 rows, 7 cols) since H≤14, W≤6 — halves the planes vs 14×14.
- header `hdr = V[0,:]` (Slice row 0); `W = ReduceSum(hdr != 0)` (header is full-width
  nonzero) → Cast int64.
- per-row tile index `idx = Mod(iotaR − 2, W)` (int64 Mod works in local ORT); rows
  0,1 give negative→wrapped indices but are overwritten anyway. `gat = Gather(hdr, idx)`
  → per-row colour; reshape (NR,1) to broadcast across columns.
- `combined = Where(iotaR<=1, V, gat_col)` (keep header+bar rows, tile the rest).
- `masked = Where(ingrid, combined, −1)` (out-of-grid sentinel −1); `Equal(masked, pal)`
  re-one-hots; `Pad` 14×7 → 30×30 output (free).

## Hidden-set assumptions
- Header always row 0, full width, nonzero; bar always row 1 (colour 5); period =
  grid width; H≤14, W≤6. All verified across 265.

## Reusable trick (added to findings.md)
PERIODIC GATHER-TILE: to repeat a length-W motif with period W along an axis, build a
per-line index `Mod(iota − offset, W)` (W a runtime scalar via ReduceSum of a presence
mask; int64 Mod is supported locally) and `Gather` the motif by it — no Loop/Tile.
IN-GRID via VALUE-0: when the output fills cells blank in the input, get the footprint
from a presence plane (Einsum with `ones(10)` weights, = channel count) NOT the value
plane (value 0 is ambiguous with padding).

Build: `scratch_task297_tilehdr.py`.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 3490→2245 (+0.441 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx5, Slicex3, Wherex2, Addx2, Lessx2, Subx2, ReduceMaxx1, ArgMaxx1, ReduceSumx1, Andx1
- working mem by dtype: bool:942B, f32:480B, u8:348B, i64:288B, f16:138B
- dominant tensor: region_oh [1, 10, 14, 6] bool (840B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduction-based feature extraction

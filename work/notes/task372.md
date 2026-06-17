# task372 — half-union v2 (cost 1978, was 6888, +1.25) [claude-derive]

Rule (266/266): fixed 11x11 grid, row 5 = 5s separator; output (5,11) =
cellwise union of top (rows 0-4) and bottom (rows 6-10) halves —
always disjoint, so the union is a plain Add of value planes.

Build (scratch_task372_union.py, opset 14, SIX nodes):
- two value-plane einsums "ih,bchw,jw,c->ij" with OFFSET row-selector
  slabs (E5t rows 0-4, E5b rows 6-10) — a slab selector IS a free
  static crop+shift, no Slice/Gather.
- VN = Add; Equal(chiota f16, VN (5,11)) -> (1,10,5,11); free bool-Pad.
- 1.3K memory + 658 params. When geometry is FIXED (one input shape),
  selector-einsum + Equal beats everything — check shape-set size
  first on every task.

## r173 WIN — general u8-conversion sweep: 1978 -> 1868 (+gain, claude-derive). 266/266 exact.
`/tmp/u8_convert.py 372` -> dtype-only replica: value/mask/coord planes (range_probe u8-safe, non-neg int <=255) cast to u8, float-only locks (MatMul/Einsum/ReduceSum/Conv/Div/Mod/TopK) kept float, boundary Casts auto-inserted, dual-role consts split. Found by the full u8_convert sweep (scan_dtype heuristic had missed it).

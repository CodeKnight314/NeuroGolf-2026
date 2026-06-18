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

## tick66 (claude-derive, 2026-06-17): LINEAR-SELECTOR EINSUM FUSION, +0.31 (1813 -> 1333)
Computed two einsum value planes t6=Einsum('ih,bchw,jw,c->ij', i0, input, i2, i3), t7=Einsum(i1,...)
(220B f32 each), cast both to u8, Added. Einsum is linear in the row-selector -> t6+t7 = Einsum(i0+i1,
...). Fused to ONE einsum (i01=i0+i1) -> one f32 plane -> one u8 cast -> Equal -> Pad. Dropped t7
(220), one cast (55), the Add, and i1's params (150). SAFE: probed integer-valued, max sum 9 (no u8
overflow), disjoint row-selects (never both-nonzero) so u8(t6)+u8(t7)==u8(t6+t7). 266/266.

## tick-dropu8 (claude-derive, 2026-06-17): 1333 -> 1278 (+0.042). 266/266.
Dropped the u8 staging cast t8: value plane was Einsum(f32)->Cast(u8)->Equal(i4_u8). The einsum output
is integer-valued (small exact int), so float Equal(i4_f32, t8f) is exact -> -55B. NEAR FLOOR now:
einsum value plane 220 (f32-locked: input is f32 graph input) + one-hot bool 550 (1,10,5,11 required) +
selectors i01(150)+i2(330). i2 col-selector (330) is the fattest param but cols can't be cropped without
a 4840B f32 Slice. Remaining levers exhausted for this construction; logged dry.

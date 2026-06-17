# task063 — fill empty interior rows/cols with 3 (7575 -> 5752, +0.27, claude-derive)

266/266. `scratch_task063_emptylines.py` -> solved_onnx/task063.onnx. Variable size (3 sizes 10/12/14,
square), input palette {0,2,8}, output {0,2,3,8}.

## Rule (VERIFIED 266/266, S-independent form)
A cell that is 0 becomes **3** iff its ROW has <=2 nonzero cells OR its COLUMN has <=2 nonzero cells
(i.e. the row/col is empty apart from the border frame). Everything else unchanged.
(The exact "interior cols 1..S-2 all 0" form is equivalent here because the frame cells are nonzero;
the NZ<=2 form needs no grid-size S, which makes the build clean.)

## Build (5752 = 456p + 5296m; opset 14) — 14x14 crop, value+1 crop kills the IG plane
- ONE crop einsum with **pal=[1..10]** -> Vp1 = (color+1) in-grid, **0 off-grid**. This single plane
  gives everything: in-grid-bg = Equal(Vp1,1); in-grid-nonzero = Greater(Vp1,1.5); and off-grid (0)
  re-onehots to no channel for free. (No separate in-grid mask einsum needed — that was the saving
  that put it under floor; an IG-masked variant floored ~8.3K.)
- rowNZ = ReduceSum(in-grid-nonzero, W); rowFill = Less(rowNZ, 2.5); same for cols.
- fill = (rowFill OR colFill) & in-grid-bg.
- outp1 = Vp1 + 3*fill  (bg->1->ch0; filled bg->4->ch3; color c -> c+1 -> ch c).
- Pad(outp1, value=0) to 30x30, Equal(arange(1,11)) -> free output (0 matches no channel).

## NEW primitive (findings.md): VALUE+1 CROP to distinguish in-grid-bg from off-grid WITHOUT an IG
plane. For a sub-grid task whose output keeps color 0 (in-grid bg must stay channel-0, off-grid must
be no-channel), crop with pal=arange(1,11) so the value plane is color+1 in-grid and 0 off-grid; then
in-grid-bg=Equal(plane,1), and the value+1 re-onehot Equal(plane+delta, arange(1,11)) gives a free
output with no in-grid mask. Saves an entire IG crop einsum + masking chain (~2.3K @14x14). Only when
color 0 belongs to the OUTPUT palette (else the simpler arange(0,10)/Pad-99 from r118 is even cheaper).

## HIDDEN-SET: square grids <=14; framed (border nonzero); fillable = row/col NZ<=2. Principled.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 5752→2452 (+0.853 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: ReduceSumx2, ReduceMaxx2, Equalx2, Slicex1, Maxx1, Orx1, Castx1, Andx1, Padx1, Wherex1
- working mem by dtype: bool:1516B, f32:908B
- dominant tensor: fill [1, 1, 30, 30] bool (900B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; reduction-based feature extraction

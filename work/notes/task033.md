# task033 — union-fold template completion across a 3×3 cell grid

**DONE: 55161 → 11427 (+1.57, claude-derive, r74). 265/265 exact.**
Build `scratch_task033_unionfold.py`. Fixed 17×17. (Old net was opset-10,
49 params — entire 55K was full-30×30 f32/f16 planes; classic small-fixed-grid crush.)

## Rule (numpy-verified 265/265, fixed 17×17, full palette)
The grid is a 3×3 array of 5×5 cells separated by full lines of colour **S**
(separators ALWAYS at rows/cols 5 and 11; S = grid[5,5]). Each cell holds a
partial stamp drawn in one mark colour. The **template T = the OR-union of all
9 cells' marks** (a 5×5 mask). Output fills every cell up to T:
- positions a cell already marked → keep the original mark colour;
- template positions a cell left empty → paint **S** (the separator colour);
- non-template positions → background 0. Separator lines stay S.
(Equivalently: every cell is completed to the common shape; newly-added pixels
are the separator colour.)

## ONNX construction (V-domain, crop+pack, OR-fold via Reshape+ReduceMax)
- **Einsum crop** `"nkij,k,pi,qj->npq"` with weights arange(1..10) and a (17,30)
  eye-selector `Esel` builds the value plane **directly at (1,17,17)** — no
  30×30 f32 Conv plane (that single (1,1,30,30) f32 = 3600B was most of the old
  cost). Esel reused for both row+col operands = one 510-param init.
- `Sv` = V[5,5] (Gather row5,col5) = separator colour in V-domain (S+1).
- **Pack** out the separators: Gather rows then cols by `keep=[0..4,6..10,12..16]`
  → `Vp` (15,15). Marks = `Vp>1.5` (in packed domain only bg(1) or mark exist —
  S lives only on the removed separator lines, so the >1.5 test is exact).
- **OR-fold**: Reshape MARK (15,15)→(3,5,3,5)=[a,i,b,j] (packed row 5a+i ⇒ this
  layout is exact), ReduceMax axes=[0,2] keepdims → (1,5,1,5)=template, Expand
  →(3,5,3,5), Reshape→(15,15) = TILE broadcast to all cells.
- Fill: `Where(MARK, Vp, Where(TILE, Sv, 1))` (packed 15×15).
- **Expand back** 15→17 via Gather with `ridx=[0..4,0,5..9,0,10..14]` (placeholder
  0 at sep rows), then `Where(sepmask const, Sv, …)` repaints the separator lines.
- Pad 17→30, `Equal(·, arange1..10)` → output.

## Hidden-set assumptions
- Always 17×17, 3×3 cells of 5×5, separators at 5,11 (verified 265/265). Two
  non-bg colours per example: one separator S, one mark colour. Template is the
  union of the 9 cells (every example has ≥1 "complete" cell, but the union is
  the robust formulation and is what was verified). Reflection-free; no cell ever
  carries two different mark colours.

## Reusable trick (added to findings.md)
EINSUM-CROP to N×N skips the 30×30 f32 Conv plane entirely; OR/MAX-fold of a
periodic cell lattice = Reshape to (blocks, cell, blocks, cell) + ReduceMax over
the block axes + Expand back. Re-insert fixed separator lines with a baked
sepmask const + Where.

Build: `scratch_task033_unionfold.py`.

## u8 value-chain golf (11427 -> 6954, +0.497, claude-derive, r144-pending). 265/265. scratch_task033_u8.py
Whole net after the input-coupling Einsum (Ve f32, locked) is a value plane {1..10} + {0,1}
markers built ONLY by Cast/Reshape/Gather/Where/ReduceMax/Expand/Greater/Pad/Equal -- NO
arithmetic, every op u8-OK. Cast(Ve->u8) exact. THRESHOLD COLLAPSE x2: oh=1.5->u8 1
(Vp>1.5==Vp>1 on ints), half=0.5->u8 0. pal/c1->u8. Found by fleet dtype scanner + range-probe.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 6954→3289 (+0.749 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Gatherx4, Slicex2, Padx2, Castx1, Notx1, Andx1, Wherex1
- working mem by dtype: bool:2040B, f32:1196B
- dominant tensor: ch0 [1, 1, 17, 17] f32 (1156B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1

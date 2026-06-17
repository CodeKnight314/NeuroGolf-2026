# task198 — leaky lattice blocks (cost 24992, was 46909, +0.63) [claude-derive]

Rule (266/266): regular lattice, one line color, holes in walls.
Block -> 4 iff an EDGE hole (0-cell on exactly ONE wall line) lies on
its bounding walls, else 3. ALL holes paint 4 themselves, but CORNER
holes (wall-row AND wall-col intersections) do NOT spread to blocks.
Walls keep color. Grids <= 29 (full-30 canvas, no E-selector).

Build (scratch_task198_leaky.py, opset 14, 55 params!):
- walls: nonzero row/col count > 0.6*extent; band index = CumSum(wall
  flags) (f32 CumSum; inclusive => wall row r is adjacent to bands
  bnd-1 and bnd).
- (B=7,30) matrices: membership RB = [bnd==b] AND not-wall AND in-grid;
  adjacency WRadj = [bnd==b OR bnd==b+1] AND wall. e1=[bnd==b] shared.
- block 4-ness WITHOUT hole planes: g1 = einsum("rc,br,ac->ba",
  zeroplane, WRadj_rows, CB_cols) — the exactly-one-wall hole masks
  live entirely in the (7,30) operands (CB excludes wall cols, so
  corner holes drop out for free). g2 = the transpose-equation twin.
- spread back: cell4 = einsum("ba,bi,aj->ij", b4, RB, CB).
- paint: Where(Or(onwall, c4b), 4, 3) -> Where(z, ., VPh) -> NaN
  out-grid -> Equal palette free output.

## r205 DRY (claude-derive) — confirmed FLOORED under dtype (slack 3.0 is a family-floor artifact)
f32prof.py: big f32 t13 [30,30]=3600B is the VALUE plane = Einsum(input,w) → READER-WALLED
(variable grid, can't f16 without casting the f32 input). The only SAFE-f16 f32 = the tiny [30,1]
band/count planes (t21/22/32/33/34/35/36/46/23/24 = 968B total) → +0.023, negligible. t28/t30 are
FRACTIONAL (FRAC). All f16 planes (t16/t56/t57/t61/t44/45/54/55/60) feed/come-from f16 EINSUMS (no
u8 Einsum kernel → can't vdemote). bool (7009B) can't demote; the row/col twins are intrinsic, no
clean lever-O fold without an algo rebuild. 13 passes confirm: true floor ~21K, NOT the family 910.
Don't re-audit under dtype/crop (var-grid)/fold — only an algorithmic rebuild could help.

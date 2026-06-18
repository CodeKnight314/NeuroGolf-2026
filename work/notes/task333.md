# task333 — 3-square ray connectors (SOLVED, 265/265)

cost 24585 (blend-wguesdon) -> 10715 (claude-derive,
scratch_task333_rays.py), gain +0.83.

## Rule (verified 265/265)
10x10; one 2x2 square of 3s + scattered dots. Dots sharing a row/col
with the square get a connecting ray (between square and dot,
exclusive both) in the dot's color. <=1 dot per half-line (probed).

## Architecture (10715 = 535 params + 10180 B, 10-frame)
- V1 einsum; dot = (Vh > 1.5) & ~three (V1-domain: empty = 1!).
- Per direction (4x): square-reach = Min(tri-MatMul prefix, 1); dot-
  reach = Min(opposite tri-MatMul, 1); seg = product; ray color via
  VALUE-CARRYING vector vvec = ReduceSum(Vdot * square-reach, axis)
  (works because <=1 dot/half-line); contrib = seg * vvec broadcast.
- RAYV = sum of 4 contribs (rays provably disjoint on empty cells;
  square/dot cells excluded by the empty mask).
- VO = Where(RAYV > .5 & empty, RAYV, Vh); Pad 30; Equal pal1.

## 2026-06-16 u8 output-frame demote (-> 9915, r218) [claude-derive]
Output frame Cast-before-Pad (generic_u8frame.py): value plane `t60` (integer, range-probed,
<256) -> Cast u8 -> Pad u8 (1800B->900B) -> Equal(u8 palette) -> output. Byte-exact,
function-preserving (hidden-SAFE even if WALL). Value path ['Einsum', 'MatMul', 'Min', 'ReduceSum']-locked
(no u8 kernel) -> FLOORED for further dtype at 9915. The value-path lock does NOT block the
frame; a prior value-path DRY audit (if any) is orthogonal.

## Pass (claude-derive) 9915 -> 9516, +0.0411 [scratch_task333_dotreachbool.py]
DOT-REACH -> BOOL. The 4 dot-reach planes t25/t33/t42/t51 = Min(matmul,1) feed ONLY their seg-product
Mul. Triangular-MatMul prefix sums are integer-valued so Min(x,1)-as-0/1-multiplier == Greater(x,0.5).
Demoted each to bool (Greater(matmul, i6=0.5), reused existing 0.5 const) and rewrote seg Mul(sqreach,
dotreach) -> Where(dotreach_bool, sqreach_f16, 0). 4x 200B f16 -> 100B bool (-400B). SQ-reaches stay
f16 (also feed the value-extraction Mul -> dtype-join). Ray machinery otherwise float-locked
(MatMul/Min/ReduceSum producers). t333 now near floor.

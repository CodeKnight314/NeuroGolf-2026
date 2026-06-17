# task163 — 4-marker block teleport (SOLVED, 267/267)

cost 23949 (blend-biohack44) -> 5821 (claude-derive,
scratch_task163_teleport.py), gain +1.41.

## Rule (verified 267/267)
11x11, 3x3 block lattice (5-lines rows/cols 3,7). The unique 4-cell:
source block B = (r4//4, c4//4), local pos L = (r4%4, c4%4) = TARGET
block index. Output = clean lattice + source block 3x3 content copied
to block L (everything else cleared).

## Architecture (5821 = 400 params + 5421 B, 11-frame)
- V1 einsum; 4-pos via flat ArgMax + Div/Mod 11; B/L via Div/Mod 4;
  delta = 4*(L-B).
- Source-masked V plane (band And vectors from 4*B scalars); moved by
  TWO wrap Gathers (Mod idx) — wrap artifacts impossible: masked
  source rows only reachable at the true target (offset +-11 leaves
  the frame).
- Lattice plane from iota Equals (3,7); VO = Where(lat, 6,
  Max(shifted, 1)); Pad 30; Equal pal1.

## r145 (claude-derive) u8 AUDIT -> DRY (Max-locked value plane + Mod/Div index arith)
value plane t60=Max(t52,i4=1) (clamp-min, u8 Max NO kernel) -> t61=Where/t62=Pad(1800B) forced f16.
ArgMax-index decoded via Div/Mod (t22-t33) = float index arith. Max(t52,1)==Where(Equal(t52,0),1,t52)
for non-neg int (rule-preserving rewrite) would unlock t60/t61/t62->u8 (~+0.13) but adds 2 nodes and
touches the rule -> deferred. FLOORED for pure dtype.

## 2026-06-16 u8 output-frame demote (-> 5042, r218) [claude-derive]
Output frame Cast-before-Pad (generic_u8frame.py): value plane `t61` (integer, range-probed,
<256) -> Cast u8 -> Pad u8 (1800B->900B) -> Equal(u8 palette) -> output. Byte-exact,
function-preserving (hidden-SAFE even if WALL). Value path ['Div', 'Einsum', 'Max', 'Mod']-locked
(no u8 kernel) -> FLOORED for further dtype at 5042. The value-path lock does NOT block the
frame; a prior value-path DRY audit (if any) is orthogonal.

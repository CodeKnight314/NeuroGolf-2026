# task324 — seed X-rays over banded regions (SOLVED, 266/266)

cost 48670 (blend-biohack44) -> 19860 (claude-derive,
scratch_task324_xrays.py), gain +0.90.

## Rule (derived from data, numpy-verified 266/266)
Grids <= 20x20, two region colors R1 (majority) + R2 in band/overlay
structure, plus 2-3 seed cells in exactly 2 seed colors (a seed color
can repeat). Every seed casts full diagonal X rays across the grid;
each non-seed ray cell is repainted with the seed color mapped to the
cell's OWN color. Mapping: each seed color sits on one region color.
Region under a seed (structural, NOT neighbor-majority — corner seeds
break that, cost 3 fails): overlay O = the region color owning
complete rows/cols (complete = zero cells of the other region color;
if both qualify it is a partition and either choice works — prefer
R1); under-seed region = O iff seed's row or col is O-complete, else
base.

## Architecture (19860 = 2167 params + 17693 B, 20-frame)
- V1-domain einsum; R1 = ArgMax(counts), R2 = ArgMax(counts with R1
  zeroed via Where).
- isR1/isR2/seed planes; line flags rowNoX = Equal(ReduceMax(row), 0)
  ANDed with in-grid row/col flags.
- haslineR1 = any(rowNoR2) or any(colNoR2) -> overlay select. Bool
  Where has NO ORT kernel — select f16 flag vectors arithmetically
  (hl*rowNoR2 + (1-hl)*rowNoR1), regO16 = Max(row, col) broadcast.
- mapO/mapB = ReduceMax(Vh * seed16 * regO16 / * (1-regO16));
  per-value paint colors mapR1/mapR2 = scalar f16 Where on hasline.
- Rays: ONE Conv of seed16 with a 39x39 X-KERNEL (eye + anti-eye,
  pads 19) -> seeds-per-diagonal counts -> Greater(0.5). 1521 params
  buys the whole multi-seed diagonal union (no per-seed extraction).
- Paint: Where(ray & isR1, mapR1, Vh) then isR2; seeds (neither
  plane) survive automatically. Pad 30, Equal pal1.

## Hidden-set assumptions
- <= 20x20; exactly 2 region + <= 2 seed colors, each seed color on
  one region type; region structure = complete-line overlay/partition
  (same family the structural formula encodes).

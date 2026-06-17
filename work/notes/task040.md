# task040 — nearer-border recolor (cost 7868 -> 4371, +0.59) [claude-derive]

Rule (verified 266/266): fixed 10x10. Two solid opposite borders — EITHER col0 & col9 (vertical
case) OR row0 & row9 (horizontal case), each a single solid color. Every interior marker cell is
recolored to the NEARER border's color: by column-half in the vertical case (cols 0-4 -> left
color, 5-9 -> right), by row-half in the horizontal case (rows 0-4 -> top, 5-9 -> bottom).

## Construction (N=10 — uniform "recolor every nonzero cell to a border-color field")
- Key: the border cells lie in their own half, so the field maps them back to their own color.
  Thus a SINGLE rule "outV = nz * field" recolors markers AND preserves borders, no masking-out.
- V crop -> Vh; nz = Greater(Vh,0). Border colors: cl/cr/ct/cb = ReduceMax of col0/col9/row0/row9.
- Orientation: vert = (col0 nonzero-count == N). vf = Cast(vert).
- vfield[j] = cl*leftHalf[j] + cr*rightHalf[j] (constant half masks (1,1,1,N), column-only).
  hfield[i] = ct*topHalf[i] + cb*botHalf[i] ((1,1,N,1), row-only).
- field = vf*vfield + (1-vf)*hfield (broadcasts (1,1,1,N)+(1,1,N,1) -> (1,1,N,N)). outV = nz*field.
  value+1, Pad to 30, Equal(palp1). The wrong-orientation branch is multiplied by 0, so its
  garbage colors never matter.

cost 4371 (params 374, memory 3997) — the 1800B Pad + V/Vh/nzf/field/outV/Vp1 planes; the four
border colors and the orientation flag are free scalars.

## Hidden-set assumptions
Fixed 10x10; exactly two solid opposite borders (vertical XOR horizontal, mutually exclusive in the
data — col0 count distinguishes); even width so no equidistant center column. arc-gen covers both
orientations, all colors, marker positions.

## Reusable: ORIENTATION-SELECTED COLOR FIELD. When a rule has two mirror cases (row-wise vs
col-wise), build BOTH fields as broadcastable (1,1,1,N) and (1,1,N,1) constants*scalars, detect
the case with one scalar flag, and blend f = flag*A + (1-flag)*B — the two shapes broadcast to the
full plane for free. "Recolor every nonzero to the field" beats masking-out borders when the field
already self-maps the borders. (Companion to task045's row-predicate fill.)

## u8 value-chain golf (claude-derive, r144-pending). scratch_u8_einsum_batch.py
Einsum value-plane family: V=Einsum(input) f32 locked -> Cast f16 -> select/arith value chain
(non-neg ints, range-probe verified) -> u8. See scratch for per-task zone split (342: ArgMax
occupancy+coord stay f16, SPLIT one16; 40: ReduceSum count chain stays f32). Pure dtype golf.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 2845→2270 (+0.226 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Slicex5, Wherex4, ReduceMaxx2, ReduceMinx2, Subx2, Lessx2, Equalx2, Convx1, Castx1, Andx1
- working mem by dtype: bool:1103B, f16:698B, f32:400B
- dominant tensor: output_10 [1, 10, 10, 10] bool (1000B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction

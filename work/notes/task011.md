# task011 — no-8 key block upscaled (cost 19405 -> 4292, +1.51) [claude-derive]

Rule (verified 267/267): fixed 11x11 = a 3x3 array of 3x3 blocks separated by color-5 lines at
rows/cols 3 and 7. Every block contains exactly one each of {2,3,4,6}; 8 of the 9 blocks also hold
a single 8. The UNIQUE block with NO 8 is the key. Output = that key block UPSCALED 3x (each of its
cells becomes a solid 3x3 block) with the separators re-added. Equivalently: output block (i,j) is
solid-filled with keyblock[i,j] (0 -> empty). The key block's own {2,3,4,6} layout dictates which
output blocks light up and in what color.

## Construction (block-structured Einsums, constant selector matrices)
- BR (3,11): BR[a,r]=1 iff r in block-row a {4a,4a+1,4a+2}. RA (3,3,11): RA[a,i,r]=1 iff r==4a+i
  (exact-cell selector).
- block8 = Einsum("nmrc,ar,bc->nmab", (V==8), BR, BR) -> per-block 8 count; keysel = Equal(block8,0)
  picks the no-8 block (unique).
- keyblock[i,j] = Einsum("nmab,nmrc,air,bjc->nmij", keysel, V, RA, RA): RA picks exact rows/cols,
  keysel picks the block -> V at the key block's local (i,j). (4-input Einsum; ORT handles it.)
- out = Einsum("nmij,ir,jc->nmrc", keyblock, BR, BR) fills each output block solid with keyblock[i,j]
  (0 at separators since BR[.,3]=BR[.,7]=0); + 5*sepmask for the separator lines. value+1, Pad to 30,
  Equal(palp1). Separator color 5 -> value 6 -> channel 5; works automatically.

cost 4292 (params 614, memory 3678). +1.51 — the highest-cost fixed-grid net remaining, and the
"relational key" turned out to be a clean upscale once the no-8 key block was identified.

## Hidden-set assumptions
Fixed 11x11; 3x3 blocks, separators at 3/7, color 5; every block has one each of {2,3,4,6}; exactly
one block lacks an 8 (held 267/267, nkeys==1 always). arc-gen covers key-block position & layout.

## Reusable: BLOCK-GRID OPS via two constant selector matrices. BR (nblocks x N) pools/places whole
blocks; RA (nblocks x local x N) addresses exact cells. block-reduce = Einsum("...rc,ar,bc->...ab");
upscale/place = Einsum("...ij,ir,jc->...rc"). Identify a special block by a per-block predicate
(here: ReduceSum/Einsum of a marker mask == 0). Handles separator-gridded ARC tasks cheaply.

## u8 final-tail (r148): 4292 -> 3271 (+0.272, claude-derive)
Multi-Einsum core (V/block8/keyblock/out11 all Einsum, NO u8 kernel) locks Vh/m8f/keyf/block8/
keyblock/out11. Only the post-Einsum assembly recovers: INSERT out11u=Cast(out11->u8)[0,6], then
out11s=Add(out11u,sep5u8), Vp1=Add(out11s,one16u8), padded=Pad. sep5/one16/palp1->u8. padded
1800->900 + out11s/Vp1 242->121. 265/265 byte-exact. builder scratch_task011_u8.py.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 3271→1989 (+0.497 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Convx2, Slicex2, Reshapex2, Castx2, Relux1, Addx1, Concatx1, Gatherx1
- working mem by dtype: f32:644B, u8:290B, i32:16B
- dominant tensor: patchf [1, 10, 3, 3] f32 (360B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse

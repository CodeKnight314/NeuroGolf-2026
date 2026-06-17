# task049 — smallest region -> solid block at origin (8704 -> 5446, +0.47) [claude-derive]
# (was parked "rule clean 268/268 BUT @8704 = below the primitive's ~9-11K crop floor" — but it
#  doesn't NEED a crop: the output is a SYNTHESIZED solid block, built as a free outer-product.)

Rule (numpy-verified 268/268, no ties): the grid has several solid monochrome rectangles (+ some
notched shapes) on a 0 background. Output = the nonzero color with the FEWEST cells, drawn as a SOLID
block at the ORIGIN sized to that color's bbox (bh x bw). The min-count color's region is always a
solid rectangle (count==bbox area, #occ rows==bh, #occ cols==bw), so #occ gives bh,bw directly.
Output sizes 2x2..15x15 (NOT small-bounded -> the crop primitive's bounded-selector trick does NOT
apply here; but the output is synthesized, not cropped, so it doesn't matter).

## Construction (5446) — output is a 3-VECTOR OUTER PRODUCT written straight to "output" (free)
- rc=Einsum('nkrw->nkr'), cc=Einsum('nkrw->nkw') (f32->f16); cnt=Einsum('nkrw->nk') total per color.
- Hocc=ReduceSum(Min(rc,1)) = #occ rows = bh; Wocc=ReduceSum(Min(cc,1)) = bw (min region is solid).
- argmin nonzero count: push absent colors (cnt==0) and ch0 up by +99, minc=ReduceMin, selmask=
  Equal(cnt,minc)*colmask0  (unique min color, 268/268 no ties).
- bh,bw of that color via Einsum('nk,nk->n',selmask,Hocc/Wocc); rowmask=Less(iota,bh), colmask=Less(iota,bw).
- output = Einsum('nk,nr,nc->nkrc', selmask, rowmask, colmask): the (color)(rows<bh)(cols<bw) outer
  product = a solid block at origin, written DIRECTLY to "output". NO (1,30,30) intermediate at all.

cost 5446 (params 56, mem 5390). Floor = the two f32 count einsums rcF,ccF (1,10,30)=2400 + rc,cc,ro,co
f16 (4*600=2400) + tiny vectors. The output construction is FREE (outer-product einsum to "output").

## Why this beats the 8704 blend net AND why "below crop floor" was the wrong frame
The parked note assumed any win needed the one-hot CROP primitive (floor ~9K via (1,30,30) selectors),
so 8704 looked unbeatable. But task49's output is a SOLID monochrome block, which is SYNTHESIZED, not
cropped — built as a free outer-product einsum. The real floor is just the detection planes (~4800).
LESSON: "synthesized solid/striped output" tasks have a far lower floor than "crop/extract" tasks;
don't apply the crop floor to them. (-> findings.md SESSION r107.)

## Reusable primitive (-> findings.md)
SOLID-BLOCK OUTPUT = OUTER PRODUCT: to emit a solid (bh x bw) block of one color at the origin, use
output=Einsum('nk,nr,nc->nkrc', colormask(1,10), rowmask(1,30), colmask(1,30)) where rowmask=Less(iota,bh),
colmask=Less(iota,bw). Free (writes to "output"), no plane. Generalizes to any axis-aligned solid fill.
ARGMIN-OF-COUNT (no ArgMin op): push absent/excluded entries up by +BIG, minc=ReduceMin, sel=Equal(v,minc).

## Hidden-set assumptions
Exactly one nonzero color has the strict-minimum cell count (no ties), and its region is a solid
rectangle; output = that solid block at origin. Held 268/268 over train+test+arc-gen.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 5446→1251 (+1.471 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx4, Reshapex4, ReduceSumx3, Greaterx3, Wherex3, Einsumx2, Lessx2, Slicex1, ArgMinx1, Addx1
- working mem by dtype: f32:688B, u8:320B, bool:139B, i64:16B
- dominant tensor: co_row [1, 10, 30, 1] u8 (300B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction

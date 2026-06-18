# task351 — symmetry-recover a 5x5 occluded patch (11128 -> 6827, +0.49, claude-derive)

265/265. `scratch_task351_symrecover.py` -> solved_onnx/task351.onnx. FIXED 16x16 in -> 5x5 out.

## Rule (numpy 265/265)
The 16x16 grid is 4-fold symmetric (row r == row 15-r AND col c == col 15-c). A **5x5 block of
color 3** occludes part of it. Output (FIXED 5x5) = the occluded content, recovered per cell as the
**first non-3** among its 3 mirror positions: H-mirror (r,15-c), V-mirror (15-r,c), 180-rot (15-r,15-c).
(At least one mirror is always unoccluded; priority H > V > rot reproduces it exactly.)

## Build (6827 = 596p + 6231m; opset 14) — fold the mirror-flips into SELECTION MATRICES
- V (1,1,16,16) f16 via the V1-domain crop einsum `ih,bchw,jw,c,x->bxij` (KNOWN-ORT-SAFE 5-op crop).
- (r0,c0) = block top-left: three=Equal(V,3); rowHas=ReduceMax(three,W); r0=ReduceMin(iH*rowHas +
  99*(1-rowHas)) over H. Same for c0. (min index carrying a 3.)
- Instead of flipping the grid, build 4 selection matrices from (r0,c0) and let MatMul do the mirror:
    rowsel[i,r]=(r==r0+i)      rowselV[i,r]=(r==15-r0-i)
    colsel[c,j]=(c==c0+j)      colselH[c,j]=(c==15-c0-j)
  each = Equal(iota - offset, iota5). Then on Vm=Reshape(V,(16,16)):
    Bh   = rowsel  @ Vm @ colselH   (H-mirror block)
    Bv   = rowselV @ Vm @ colsel    (V-mirror block)
    Brot = rowselV @ Vm @ colselH   (180-rot block)
  All blocks are 5x5 (tiny). Combine first-non-3: out = Bh*(Bh≠3) + Bv*(Bh=3)*(Bv≠3) + Brot*(Bh=3)*(Bv=3).
- re-onehot: Reshape out5->(1,1,5,5), Cast u8, Pad value=99 to 30x30, Equal(arange(0,10) u8) -> free
  output (palette has no 0, so off-grid 99 -> no channel is clean).

## NEW primitive (findings.md): MIRROR-EXTRACT via flipped SELECTION MATRICES — never flip the grid.
To read a fixed-size sub-block at a VARIABLE (r0,c0) AND apply an axis flip in one shot: out =
Rsel @ V @ Csel where Rsel[i,r]=(r==r0+i) for identity rows or (r==R-1-r0-i) for a vertical mirror;
Csel likewise for cols/horizontal mirror. Equal(iota - r0, iota_out) builds each (out,in) selector.
Replaces a runtime-position Slice (shape-inference unsafe) AND any explicit grid-flip plane (a reversal
matmul or step=-1 Slice) with two tiny selector matmuls. Generalizes the masked-projection einsum
family to data-dependent crops with optional reflection.

## HIDDEN-SET: 16x16 fixed, full 4-fold symmetry, exactly one 5x5 color-3 occluder anywhere (incl.
straddling center -> handled by the 3-way first-non-3 fallback). Principled (symmetry), not a fit.

<!-- padswap-note -->
## padswap (6827->6177) [claude-derive 2026-06-17]
Tail was Pad(vp[1,1,N,N])->vp30; Equal(vp30,pal)->output. Reordered to Equal(vp,pal)->[1,10,N,N] bool; Pad->output(free), dropping the 30x30 padded value plane. See work/notes/findings.md 'padswap'.

## tick64 (claude-derive, 2026-06-17): two clean wins, 6152 -> 5287 (+0.152)
1. DROP REDUNDANT RESHAPE-FOR-MATMUL (-512B, 6152->5638 +0.087): Vm = Reshape(Vf,(16,16)) was a
   pure copy of the f16 value plane Vf (1,1,16,16) made only to feed MatMul. MatMul BROADCASTS batch
   dims, so `rowsel (5,16) @ Vf (1,1,16,16) -> (1,1,5,16)` directly. Dropped Vm; downstream blocks
   become (1,1,5,5) (harmless). GENERAL LEVER: a Reshape inserted only to drop batch dims before
   MatMul is unneeded — MatMul broadcasts; feed the rank-4 tensor.
2. THR U8 DEMOTE (-351B, 5638->5287 +0.064): thr = Cast(thrB bool->f16) (1,1,16,16) fed only two
   ReduceMax (rowHas/colHas). Demoted thr->u8 + ran the row/col penalty chain in u8 (one=1,BIG=99,
   iH/iW<=15 fit u8; ReduceMax u8 works). u8 ReduceMin NOT impl -> Cast the SMALL rmask/cmask
   (1,1,16,1) back to f16 before ReduceMin.
FLOORED now: Vf32 f32 1024 (einsum input-coupled), Vf f16 512 (MatMul+Equal, u8 MatMul not impl),
the f16 selection matrices (MatMul needs float). 265/265.

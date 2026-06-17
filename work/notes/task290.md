## F16->U8 DEMOTE (lever L): 4865->4558, +0.0652. Clean GREEN tail (demot<600, missed last tick's >=600 scan). f16 body = small ints (masks/colors), no hard-op coupling -> astype(u8)+Cast to=2, byte-identical (DISABLE_ALL exact). /tmp/u8_demote.py. See findings lever (L).

# task290 — bbox of 2-color shape with colors swapped (cost 11708 -> 4865, +0.88) [claude-derive]

Rule (verified 266/266): input has ONE shape made of exactly 2 nonzero colors A,B on 0 bg. Output =
the shape's bounding box with A<->B swapped: out = (A+B) - V for nonzero cells, 0 stays 0. Output is
SQUARE, sizes {3,4,5,6} (a REDUCTION).

## Construction (value window + swap + out-of-grid mask)
- bbox of the single shape: occ = Einsum('nkij,k->ni', input, m19) [m19=[0,1..1] = colored-cell count
  per row], r0=ArgMax(occ>0), r1=ReduceMax(iota*(occ>0)), H=r1-r0+1; same for cols ([[task300]]).
- sum2 = maxColor+minColor: cnt=Einsum('nkij->nk'); present=cnt>0; maxnz=ReduceMax(chiota*present);
  minnz=ReduceMin(chiota + BIG*(1-present) + BIG*onehot0) (exclude absent colors AND ch0).
- value window Vwin=Einsum('nkij,k,pi,qj->npq',input,w10,SR,SC), SR=Equal(iota,r0+a). Single shape =>
  beyond the bbox is 0, so selectors need NO out-of-range masking.
- swap: swapped=(Vwin!=0)*(sum2-Vwin). in-grid mask M[a,b]=(a<H)&(b<W) (outer product). Vp1=(swapped+1)*M
  so out-of-grid -> 0 -> all-zero, in-bbox bg -> 1 -> ch0. Cast uint8, Pad, Equal vs [1..10] ([[task321]] uint8 pad).
- maxK=6 (observed outputs are exactly {3,4,5,6}; the generator caps at 6 -> safe, no margin needed).

cost 4865 (params 105, memory 4760) — the two computed f32 (6,30) selectors (~1440B) + 900B uint8 pad
dominate; the swap logic is tiny 6x6 f16 planes.

## Hidden-set assumptions
Exactly 2 nonzero colors (266/266), single shape, square output <=6. If hidden exceeds 6 it reverts
(bump maxK). The 2-color swap = (max+min)-V works because exactly 2 colors exist.

## Reusable: 2-COLOR SWAP in value space = (maxnz+minnz) - V on nonzero cells (no per-color planes,
no Where). Combine with the [[task300]] bbox-find + the VALUE-WINDOW variant of variable-output extract:
extract a value (not one-hot) window with plain selectors and use M[a,b]=(a<H)&(b<W) to kill out-of-grid
(needed because value space can't distinguish in-bbox bg=0 from out-of-grid=0; M makes (val+1)*M=0 outside).
Use whenever the output is a recolored crop of a single shape.

## r216 WIN — OneHot-fold selector bool, nkij variant (4558 -> 4298, +0.059, claude-derive)
SRb=Equal(iota[1,30], r0a[6,1])->[6,30] bool ->Cast-> SR f32, feeding Einsum(input,w10,SR,SC,
'nkij,k,pi,qj->npq'). r0a=aoff([0..5] const)+r0(ArgMax idx>=0) is PROVABLY >=0 (no neg-index wrap)
so SR=OneHot(Squeeze(r0a,[1])->int32, depth=30, axis=-1) is byte-identical (in-range==Equal; idx>=30
->all-0==Equal all-false; never <0). Squeeze [6,1]->[6] needed (OneHot rank = idx_rank+1; want [6,30]
not [6,1,30]). Drops SRb/SCb bool; adds Squeeze+Cast(int32)+tiny consts. NOT WALL. See findings r216.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 4258→4040 (+0.053 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 12).
- ops: Castx4, Equalx4, Wherex4, Convx3, Greaterx2, ArgMaxx2, Reshapex2, Concatx2, Addx2, Slicex2
- working mem by dtype: f32:1824B, bool:528B, f16:364B, u8:360B, i32:240B, i64:80B
- dominant tensor: crop [1, 10, 6, 6] f32 (1440B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction

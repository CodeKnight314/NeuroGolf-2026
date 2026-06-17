## F16->U8 DEMOTE (lever L): 3232->2921, +0.1012. Clean GREEN tail (demot<600, missed last tick's >=600 scan). f16 body = small ints (masks/colors), no hard-op coupling -> astype(u8)+Cast to=2, byte-identical (DISABLE_ALL exact). /tmp/u8_demote.py. See findings lever (L).

# task057 — 3x3 shape tiled horizontally x2 (cost 9656 -> 3854, +0.92) [claude-derive]

Rule (verified 265/265): fixed 8x8 -> 3x6. A single 3x3 shape at a variable position; output = the
shape tiled horizontally twice ([shape | shape]). bbox always 3x3.

## Construction (one-hot; tiling baked into the column selector)
- (r0,c0) = bbox top-left via channel-contracting Einsum 'nkij,k->ni' + ReduceMin (see [[task039]]).
- SR[a,i]=Equal(i,r0+a) a in 0..2. SC[b,j]=Equal(j, c0+off[b]) with off=[0,1,2,0,1,2] — the repeat
  in off IS the horizontal tile. extract = Einsum('nkij,ai,bj->nkab', input, SR, SC) -> (1,10,3,6)
  one-hot. output = Pad -> free. cost 3854 (memory 3794, no value-Pad).

## Hidden-set assumptions
Fixed 8x8 -> 3x6; one 3x3 shape; output is exactly 2 horizontal copies. arc-gen covers shape/pos.

## Reusable: a SELECTION MATRIX can TILE/REPEAT/REORDER while it extracts — put repeated or permuted
offsets in the (Kout, N) selector (off=[0,1,2,0,1,2] tiles x2; [2,1,0] flips; etc.). Free relayout
on top of the [[task039]] variable-offset crop. Composes with [[task130]] one-hot reduction.
## f16 dtype golf (claude-derive, r157)
f32->f16 (3854->3232, +0.176). Identical to task39 lever (big=99 finite, vals<=99 int). RETYPE consts iota/o32/big/aoff/boff f16; flip rhf/chf casts; SRf/SCf stay f32 (Einsum-input).
Replica of banked net (dtype/sentinel-only, byte-exact) -> hidden-set safe.

## r216 WIN — OneHot-fold selector bool (see findings r216 ONEHOT-FOLD, claude-derive)
Equal(iota[1,30], idx[a,1])->[a,30] bool ->Cast f32-> Einsum operand. idx = offset(>=0 const) +
ArgMax/ReduceMin/push(>=0) is PROVABLY >=0 (no OneHot neg-index wrap; empirical idx_min>=0 over all
examples). Replaced with Squeeze(idx,[1])->Cast(int32)->OneHot(depth=30,axis=-1). Byte-identical, NOT
WALL. Generalized builder /tmp/onehot_foldN.py (auto-detects all such chains in a net).

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 2700→1679 (+0.475 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Convx3, Castx3, Greaterx2, ArgMaxx2, Reshapex2, Gatherx2, Concatx1, Addx1, Slicex1, Equalx1
- working mem by dtype: f32:636B, bool:240B, u8:96B, i64:64B
- dominant tensor: crop3 [1, 10, 3, 3] f32 (360B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction

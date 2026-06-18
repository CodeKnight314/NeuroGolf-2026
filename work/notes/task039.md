## F16->U8 DEMOTE (lever L): 2320->2012, +0.1424. Clean GREEN tail (demot<600, missed last tick's >=600 scan). f16 body = small ints (masks/colors), no hard-op coupling -> astype(u8)+Cast to=2, byte-identical (DISABLE_ALL exact). /tmp/u8_demote.py. See findings lever (L).

# task039 — top-left quadrant extract (cost 7772 -> 2936, +0.97) [claude-derive]

Rule (verified 264/264): fixed 10x10 -> 3x3. A 4-fold-symmetric pattern sits in a 6x6 bounding box
at a variable position. Output = the top-left 3x3 quadrant of that bbox = input[r0:r0+3, c0:c0+3],
where (r0,c0) = bbox top-left corner.

## Construction (one-hot; variable-offset extract via selection-matrix Einsum)
- w19 = [0,1,...,1]. rowsum = Einsum('nkij,k->ni', input, w19) -> (1,30): colored-cell count per
  ROW (channel 0 AND spatial j both contracted in one op -> NO 30x30 plane). colsum '->nj'.
- r0 = ReduceMin over (rowhas ? iota : 99) -> smallest row index holding a colored cell; c0 same.
- SR[a,i] = Equal(iota, r0+a) (a in 0..2), SC[b,j] = Equal(iota, c0+b) (selection matrices, (3,30)).
- extract = Einsum('nkij,ai,bj->nkab', input, SR, SC) -> one-hot 3x3 quadrant. output = Pad(extract
  -> uint8, [..,27,27]) directly (free). See [[task130]] for the one-hot-reduction principle.

cost 2936 (params 54, memory 2882) — rowsum/colsum (1,30), masks, SR/SCf (3,30), extract (1,10,3,3);
NO value plane and NO 1800B value-Pad.

## Hidden-set assumptions
Fixed 10x10 -> 3x3; bbox always exactly 6x6 (held 264/264); 4-fold symmetry so the top-left quadrant
carries the whole pattern. arc-gen covers pattern shape, colors, and bbox position.

## Reusable: VARIABLE-OFFSET CROP via selection matrices. To extract a KxK window at a data-found
(r0,c0): get row/col occupancy with channel-contracting Einsum 'nkij,k->ni' (avoids any 30x30
plane), find the corner with ReduceMin over (has? iota : BIG), build SR[a,i]=Equal(iota,r0+a) /
SC[b,j]=Equal(iota,c0+b), and extract = Einsum('nkij,ai,bj->nkab', input, SR, SC) -> Pad to output.
This is the one-hot sibling of the [[task011]] block-selector Einsums and the shift-matrix translate
primitive — any "crop/translate a region to a fixed output by a computed offset" task fits.
## f16 dtype golf (claude-derive, r157)
f32->f16 (2936->2320, +0.235). Index/sentinel chain f16-exact: big=99 FINITE (no f16 inf, so no 0*inf=NaN), all values<=99 int. ReduceMin forces f16 (no u8). LOCK: SRf/SCf operands of Einsum(input,..) -> f32. Flip rhf/chf Cast to f16; consts iota/o32/big/aoff f16.
Replica of banked net (dtype/sentinel-only, byte-exact) -> hidden-set safe.

## r216 WIN — OneHot-fold selector bool (see findings r216 ONEHOT-FOLD, claude-derive)
Equal(iota[1,30], idx[a,1])->[a,30] bool ->Cast f32-> Einsum operand. idx = offset(>=0 const) +
ArgMax/ReduceMin/push(>=0) is PROVABLY >=0 (no OneHot neg-index wrap; empirical idx_min>=0 over all
examples). Replaced with Squeeze(idx,[1])->Cast(int32)->OneHot(depth=30,axis=-1). Byte-identical, NOT
WALL. Generalized builder /tmp/onehot_foldN.py (auto-detects all such chains in a net).

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 1866→1686 (+0.101 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 12).
- ops: Castx3, Convx2, Greaterx2, ArgMaxx2, Reshapex2, Concatx2, Addx2, Slicex1, Padx1
- working mem by dtype: f32:600B, i32:240B, u8:90B, i64:80B, bool:60B
- dominant tensor: crop [1, 10, 3, 3] f32 (360B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction

## tick63 (claude-derive, 2026-06-17): drop-cast-before-free-output, 909->819 +0.104 (crop_u8 dropped, Pad crop f32 -> output, swap pad-const to f32)

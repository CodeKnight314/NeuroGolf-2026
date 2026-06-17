# task264 — nine-piece compass assembly v2 (cost 9999, was 18099, +0.59) [claude-derive]

Rule (265/265): nine 3x3 pieces (5s + one pointer color) scattered on a
14..16 canvas; each piece's non-5 cells have centroid sign (dr,dc); the
piece goes to meta-cell (sign(dr)+1, sign(dc)+1) of a 3x3 layout;
output = the 9x9 assembly. Center piece is all 5s -> (1,1).

Build (scratch_task264_compass.py, opset 14, 36 nodes vs 535):
- corner detect: pieces may TOUCH (train0!) so occ&!up&!left FAILS;
  count plane y = Conv(occ, ones 3x3, pads [0,0,2,2]) == 9 works —
  exactly nine full windows in every example (numpy-verified). TopK(9)
  on flat y needs NO position weights and NO validity: the nine 9.0s
  strictly beat every other window, slot order is irrelevant.
- pads to (16,16) so flat/16 splits exactly (1/16 IS binary-exact;
  flat/14 with f32 reciprocal is NOT — 14m*inv14 rounds DOWN).
- piece reads: rows-Gather (9,3,16) + GatherElements (9,3,3) off the
  (16,16) chiota value-plane einsum, all f16.
- direction: dr/dc = einsum("kuv,u->k"/"kuv,v->k", Not(V==5), [-1,0,1]);
  meta base = 3*(Sign+1) (Sign in f32).
- assembly in ONE einsum "kuv,kpu,kqv->pq" with dynamic placement
  tensors A[k,p,u] = [p == bR_k+u] (9,9,3) from broadcast Equal.
- finish: Equal(out9 (9,9), chiota) -> (1,10,9,9) + free bool-Pad.

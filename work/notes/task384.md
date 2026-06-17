## F16->U8 DEMOTE (lever L): 5099->4569, +0.1098. Clean GREEN tail (demot<600, missed last tick's >=600 scan). f16 body = small ints (masks/colors), no hard-op coupling -> astype(u8)+Cast to=2, byte-identical (DISABLE_ALL exact). /tmp/u8_demote.py. See findings lever (L).

# task384 — single shape's bbox upscaled 2x (cost 6261 -> 5100, +0.21) [claude-derive]

Rule (verified 266/266): fixed 9x9 input, one shape. Output = Kron(bbox_of_nonzero, ones(2,2)) — the
shape's bounding box with every cell expanded to a 2x2 block. Output variable, max 8x10 (REDUCTION-ish).

## Construction (value space; 2x upscale via a fixed INITIALIZER matrix)
- bbox of the single shape (occ Einsum -> ArgMax/ReduceMax, [[task290]]/[[task300]]).
- value window at bbox resolution Vbbox = Einsum('nkij,k,pi,qj->npq', input, w10, SR5, SC5) -> (1,5,5).
- **2x UPSCALE via U**: Vup = Einsum('Pa,nab,Qb->nPQ', U, Vbbox, U) with U[P,a]=1 iff a==P//2, a FIXED
  (10,5) initializer (params, not memory). Cheaper than (10,30) upscale-selectors (5,30) sel + U(50 params)
  beats (10,30) sel by ~1200B. Generalizes to any integer-ratio upscale: U is (kN, N), U[P,a]=(a==P//k).
- variable-output mask M[P,Q]=(P<2H)&(Q<2W); Vp1=(Vup+1)*M; Cast uint8, Pad, Equal vs [1..10].

cost 5100 (params 144, memory 4956) — MODEST win: the data-located bbox-find (~800B) + computed (5,30)
selectors (~1500B) + 900B pad floor it near the current cost. Extract+transform on a DATA-LOCATED shape
has a ~3500-4000B floor (bbox-find + selectors can't be initializers); the big wins need a FIXED region.

## Hidden-set assumptions
Single shape, 2x upscale, bbox <=5x5 (observed max 4x5 -> output 8x10); KB=5/KU=10 gives margin. If a
hidden shape's bbox exceeds 5 it reverts -> bump KB/KU.

## Reusable: INTEGER-RATIO UPSCALE via initializer U (kN,N), U[P,a]=(a==P//k). Apply as
Einsum('Pa,nab,Qb->nPQ', U, plane, U) to upscale a value/one-hot plane kx in both axes for free (params).
Bake the crop into SR/SC and the upscale into U. Pairs with the [[task290]] variable-output M-mask.

## r216 WIN — OneHot-fold selector bool, nkij variant (4569 -> 4353, +0.048, claude-derive)
Same as t290: SRb=Equal(iota[1,30],r0a[5,1]) bool->Cast->SR f32 feeding 'nkij,k,pi,qj->npq' Einsum.
r0a=aoff([0..4])+ArgMax>=0 provably -> SR=OneHot(Squeeze(r0a)->int32,depth=30,axis=-1) byte-identical.
NOT WALL. Builder /tmp/onehot_fold2.py. See findings r216 ONEHOT-FOLD.

<!-- claude-derive 2026-06-16 -->
## fp16 demote (demote_v2.py): +0.0645 pts
Pinned-f32 island + boundary casts; byte-exact under scorer DISABLE_ALL.

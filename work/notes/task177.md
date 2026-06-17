# task177 — horizontal mirror of the shape bbox (29245 -> 7451, +1.37) [claude-derive]
# (was the board's #1 cost; parked in memory as "sequence-stack variable-output, unsolved". WRONG —
#  it's a trivial crop + horizontal flip. The "variable-output" label scared everyone off a 1-op change.)

Rule (numpy-verified 265/265): one shape (all nonzero cells) sits on a 0 background. Output = the
shape's bbox content MIRRORED HORIZONTALLY (flipped left-right). Nothing else. Output maxdim 8.
(Sanity: vert-flip matched only 4/265, 180-rot 15/265, transpose 1/265 — it is unambiguously flip-LR.)

## Construction (7451) = crop primitive with a REVERSED column selector
output[k,a,b] = input[k, r0+a, c1-b]  (rows forward from r0, cols BACKWARD from c1 = the mirror).
- nonzero bbox (NO per-color planes): rsum=Einsum('nkrw,k->nr',input,mask19), csum='nkrw,k->nw'
  where mask19=[0,1..1]. occ=Min(.,1). r1=ReduceMax(iota*rocc), r0=29-ReduceMax((29-iota)*rocc), c1/c0
  same. bh=r1-r0+1, bw=c1-c0+1. All (1,30) planes — cheap (this is why 177 @7451 << task310 @14269:
  nonzero-bbox detection needs no (1,10,30) per-color planes).
- SR rows normal: SR[a,r]=Equal(r, r0+a + 99*(a>=bh)).
- SC cols REVERSED: SC[b,w]=Equal(w, c1-b + 99*(b>=bw)). b<bw -> input col c1-b in [c0,c1]; b>=bw ->
  pushed >29 -> zero. The single Sub-vs-Add (c1-b instead of r0+a) IS the horizontal flip.
- ext=Einsum('nkrw,nar,nbw->nkab',input,SR,SC) -> (1,10,9,9), Pad -> output. cap=9 (>max frame 8).

cost 7451 (params 125, mem 7326). Channel 0 inside the bbox is preserved correctly (a 0-hole in the
shape re-onehots to channel 0 = color 0); out-of-bbox a/b>=size -> all-zero (correct out-of-grid).

## Reusable primitive (-> findings.md)
MIRROR/FLIP VIA CROP-SELECTOR DIRECTION: a horizontal mirror of a cropped window is the crop primitive
with the column shift matrix built as c1 - b (decreasing) instead of c0 + b (increasing). Vertical flip
= same on rows (r1 - a). 180 = both. Transpose = swap the einsum's a/b index letters. ZERO extra cost
over a plain crop — any reflect/transpose of an extracted region is one selector tweak.

## Hidden-set assumptions
Exactly one nonzero shape; output = its bbox flipped left-right; bbox maxdim <= 8 (-> cap=9, margin +1
over observed max 8 across all 265). If hidden has a shape >9 this breaks (Kaggle verify reverts).
Held 265/265 over train+test+arc-gen.

## r216 WIN — OneHot-fold selector bool (7451 -> 6881, +0.080, claude-derive)
Same lever as t091/t029 (see findings.md r216 ONEHOT-FOLD). SRt[1,9] -Reshape(sh191)-> SRt3[1,9,1]
-Equal(iotar[1,1,30])-> SR_b[1,9,30] bool -Cast-> SR f32, feeding terminal Einsum(input,SR,SC). Replaced
with SR=OneHot(Cast(SRt,int32),depth=30,values=f32[0,1],axis=-1). NB index vector SRt_i shape = SRt's
[1,9] (output rows), depth=30 (input rows). Dropped SR_b/SC_b + SRt3/SCt3 + iotar/sh191. BYTE-IDENTICAL,
NOT WALL. Generalized builder /tmp/onehot_fold.py (depth=len(iotar), idx vi = SRt's shape).

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 6881→5497 (+0.225 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 12).
- ops: Subx6, ArgMaxx4, Slicex4, Reshapex4, Concatx4, Castx3, Convx2, Greaterx2, Addx2, Padx1
- working mem by dtype: f32:2800B, u8:1280B, i32:480B, i64:256B, bool:60B
- dominant tensor: crop [1, 10, 8, 8] f32 (2560B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); Einsum/Conv value-plane collapse; reduction-based feature extraction

# task298 — concentric-ring color cycle-shift (3009 -> 1024, +1.08, claude-derive)

FIXED-ish: every grid 6x6 (3 rings) or 8x8 (3 colors, period-3: ring3==ring0), output same size.
ALWAYS exactly 3 distinct colors (267/267 train+test+arc-gen). NOT a wall task. The prior 3009 net
(see HISTORY) built P via GridSample + a fused MULTI-operand einsum; this rebuild is a lean 4
2-operand einsums and ~3x cheaper.

## RULE (numpy 267/267)
Concentric 1-px square rings; colors cyclically shift one ring OUTWARD: out_ring(d) = color of
ring d-1, outermost wraps to innermost. == a 3-CYCLE of the ring colors [v0,v1,v2] (outer->inner):
  colormap  v1->v0,  v2->v1,  v0->v2   (every cell of color c -> color one ring outward).
It's a pure per-pixel COLOR PERMUTATION (out = colormap(in), 267/267 cellwise-consistent).

## BUILD (1024 = 24 params + 1000 mem; opset 14, all f32) -- P as a RUNTIME permutation matrix
The transform = recolor by a 10x10 permutation P, P built at runtime from the 3 ring colors:
  - in3   = Slice(input, top-left 3x3)            # all 3 rings sit on its diagonal (1,10,3,3)
  - S3    = Einsum('nchw,hw->nch', in3, eye3)      # diagonal one-hot (1,10,3) = [oh(v0),oh(v1),oh(v2)]
  - Sroll = Einsum('ncp,pq->ncq', S3, R3)          # roll left 1: [v1,v2,v0]  (R3[p,q]=1 iff p=(q+1)%3)
  - P     = Einsum('nip,njp->nij', S3, Sroll)      # P[v0,v1]=P[v1,v2]=P[v2,v0]=1  -> the 3-cycle
  - output= Einsum('nij,njhw->nihw', P, input)     # per-pixel recolor, writes "output" = FREE
All four are 2-operand (matmul-safe) einsums; no Where, no Conv, no value plane, no ring geometry.
Off-grid one-hot is all-zero so the recolor leaves it all-zero (matches expected). Color 0 is just
another color in the cycle (handled, e.g. ex0 maps 0->2).

KEY: the einsum recolor 'nij,njhw->nihw' (P @ input over the channel axis) is 404B CHEAPER than
Reshape(P,(10,10,1,1)) + Conv(input,P): it skips the (10,10,1,1) weight tensor AND the Conv, and
still writes the free output. (Conv variant = 1428; einsum variant = 1024.)

## NEW primitive (findings.md r125): COLOR-PERMUTATION-as-RUNTIME-MATRIX. Any task that is a
per-pixel color remap whose mapping is DATA-DEPENDENT = build a (1,10,10) permutation/relabel
matrix P at runtime, then out = Einsum('nij,njhw->nihw', P, input) -> free output, no Conv weight.
Build P from one-hots of the source colors: P = Einsum('nip,njp->nij', SRC, DST) places SRC[*,p]
-> DST[*,p] for each sample p. A CYCLIC relabel (shift the present colors by one) = SRC=color
sequence one-hot, DST=SRC rolled by a tiny KxK roll matrix. Reading the color sequence off a short
diagonal slice (here 3x3) is far cheaper than any ring-geometry / ArgMax / per-cell Gather.

## HIDDEN-SET: assumes exactly 3 ring colors (period-3). All 267 local incl arc-gen are 3-color
(arc-gen is the distribution sampler), so hidden-safe. A hypothetical >3-color (period-4) hidden
grid would mis-map (the 3-cycle ignores a 4th ring) and REVERT in the verify round -- no canon
risk. If that ever happens, the general first-4-diagonal + self-loop-removal + wrap-conditional
algorithm (verified 267/267 in numpy too) handles 3 OR 4 colors at ~2806 cost (+0.06 only).

## HISTORY: prior 3009 net (claude-derive, was 7380) built the SAME P (10,10,1,1) but via a
GridSample static-diag ring stack D4 (1,10,15,1) + a fused multi-operand einsum
"bcjx,brkx,jk,k->crxb" emitting the conv weight directly, + a wrap-pair outer product. Correct but
fat; the 3-color insight (read only 3 diagonal cells, a pure 3-cycle, einsum recolor) collapses it.

## tick82 — FLOOR ANALYSIS (dry). Minimal 5-node Einsum net (3x3 color-permutation transform), cost
1024. P (1,10,10) f32 400B and in3 (1,10,3,3) f32 360B are Einsum/reader-coupled to f32 input (final
Einsum(P,input) forces P=f32). Fusing P away makes it WORSE (intermediate Q (1,3,30,30)=2700B). Optimal.

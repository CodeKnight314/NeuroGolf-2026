# task 069 — derive log (2026-06-11)

## Rule (verified 264/264 in numpy BEFORE building)
10x10 grid holds one template (connected non-0 non-8 shape) and K copies (max 3)
of its FOOTPRINT drawn in color 8. Output: stamp the template values onto every
8-copy footprint-aligned; erase the original template. All examples 10x10; stamps
never overlap; footprint never false-matches across component gaps.

## What was there before (70246, blend-wguesdon, 13.84 pts)
Conv locates 8-blocks; Gather+Mul chains (176 Mul ops) compute per-block offsets;
OneHot selects template; ReduceSum accumulates replacements.

## New net (20190, 15.09 pts, +1.25) — DYNAMIC CONV WEIGHTS, opset 14
The template itself becomes the conv kernel — no per-position unrolling at all:
1. `xc` = Slice crop 10x10 (4000 B); `F` = footprint via 1x1 Conv over channels
   (10 params); `M` = Slice ch8.
2. **Correlation with a data-dependent kernel**: `C = Conv(M, W=F, pads=9)`
   (1,1,19,19). ONNX Conv accepts ANY tensor as W, not just initializers —
   local ORT runs it fine. `peaks = Equal(C, ReduceSum(F))` marks exact-fit
   offsets (float Equal exact on small-int floats; opset-14 legal).
3. **Stamp all K copies in ONE op**: `S = ConvTranspose(peaks, W=xc*F, pads=9)`
   → exactly (1,10,10,10), no flip/transpose needed (ConvTranspose pads CROP the
   output and its kernel indexing is already the convolution we want).
4. Background: 1x1 Conv with bias (out0 = 1 − Σ S_v; identity rows otherwise,
   110 params). `Pad` 10x10→30x30 writes straight to `output` (0 memory).

## Generalizable tricks (added to findings)
- Dynamic Conv/ConvTranspose weights = content-dependent template matching AND
  stamping. Any "find shape X, copy it to markers" task collapses to
  correlate→Equal→ConvTranspose, ~20k at 10x10 grids.
- ConvTranspose with pads=k crops its own output — replaces flip+Transpose+Conv
  (saved 8000 B / 2 nodes here).

Build: scratch_task069_corr.py (repo root).

## f16 DTYPE GOLF (2026-06-14, claude-derive): 20190 -> 14344 (+0.34)
Every tensor carries only small-integer values — footprint counts <=~50 (f16 exact
to 2048), stamp/template one-hots {0,1}, recolor outputs {0,1}, and Equal stays exact
(counts are integers). So the WHOLE pipeline is f16-safe (264/264). The 3 prior dry
passes were golfsearch's auto-fp16 FAILING here: the Conv/ConvTranspose WEIGHTS are
DYNAMIC runtime tensors (F as Conv kernel, T=xc*F as ConvTranspose kernel), not
initializers — the auto-pass only casts initializers, so it can't convert this net.
Hand-built f16 (scratch_task069_f16.py): cast the input crop xc f32->f16 right after
the Slice; the three big [1,10,10,10] planes (xc,T,S,full) + the 19x19 corr (C,pkf)
all halve. The ONE forced f32 plane is the input-crop Slice (xc32, 4000B, consumed
only by the cast) — irreducible for THIS construction (f32 input + must-crop).
LESSON: dynamic-weight Conv nets are f16-golfable BY HAND even when golfsearch says dry.
GAP TO BEAT: a competitor baseline has this at ~10000 (~4K under us == ~the xc32 f32
plane) — likely a non-cropping or alternative-stamp construction; reopen with a fresh
structural idea (avoid materializing a separate f32 10x10x10 crop).

## r174 WIN — ONE-HOT -> VALUE-PLANE COLLAPSE: 14344 -> 5343 (+0.988, claude-derive). 264/264 exact.
The 14344 net ran the whole dynamic-Conv pipeline in FULL 10-channel one-hot: five [1,10,10,10]
planes (xc32 4000B f32, xc/full/T/S 2000B f16 each = 12K). But Conv-correlation + ConvTranspose-
stamp is LINEAR, so it collapses to a 1-channel VALUE plane (each [1,10,10,10] -> [1,1,10,10], 10x):
  vp = Einsum('nchw,c,Hh,Ww->nHW', input, arange, eye10x30, eye10x30) -> value plane (crop+collapse).
  M=(vp==8) 8-copies; F=(vp!=0)&(vp!=8) footprint; tmpl=vp*F. C=Conv(M,F,pad9); pk=Equal(C,sumF);
  S=ConvTranspose(pk,tmpl,pad9) -> [1,1,10,10] VALUE plane of stamps (linear => value of one-hot
  stamp; stamps never overlap => 1 template value/cell).
KEY: OUTPUT = S only. Template erased (no peak stamps its own loc => S=0); bg = value 0 (implicit)
=> the [1,10,10,10] background-fill Conv ("full", 2000B) VANISHES entirely. Re-onehot via
Pad(S->[1,1,30,30], cval=100 not-in-palette) -> Equal(palette) -> output free (task364 r162 trick).
Float-locked Einsum/Conv/ConvTranspose/ReduceSum stay f16; only the padded value plane is u8.
Build: scratch_task069_vplane.py. GENERAL: any one-hot-domain linear correlate/stamp net on a
fixed grid collapses to a value plane at ~1/10 the memory + drops the bg-channel fill.

## tick45 (claude-derive) — CONV-BIAS THRESHOLD FOLD: 5343->4987 (+0.069), 264/264 exact
The correlation tail had `C=Conv(Mf,F,pads9)` [1,1,19,19] f16 -> `pkb=Equal(C,N)` BOOL
[1,1,19,19] (361B) -> `pkf=Cast(pkb)` f16 (722B) -> ConvTranspose. C is integer-valued
(count of overlapping {0,1} cells; =N at exact footprint match, <=N-1 otherwise).
FOLD the threshold into the Conv BIAS: B = 1 - N (Reshape N->[1], Sub(one,Nr); Conv
accepts a NON-CONSTANT bias just like its non-constant weight F). Then C' = Conv(Mf,F,B)
= C+1-N, so Relu(C') = exactly 1 at peaks, 0 elsewhere (C=N-1 -> C'=0 -> Relu 0). Replace
Equal+Cast with a single `Relu(C')` -> pkf (reuses the 722B f16 slot the Cast had).
NET: drop the 361B bool peaks plane (bias/Nr are [1] ~4B). ConvTranspose unchanged.

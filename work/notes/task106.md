# task106 — 2x upscale (each cell -> 2x2 block), input 2x2|3x3 -> output 4x4|6x6

RULE (266/266): output = Kronecker(input, ones(2,2)) = each input cell becomes a 2x2 block.
Input (H,W) in {(2,2),(3,3)}, output (2H)x(2W). The 6x6 frame holds the 4x4 case with the
unused 5th/6th rows/cols = sentinel 255 (empty, matches no palette).

## r170 WIN — Einsum value plane (1164 -> 873, +0.288, claude-derive). 266/266.
`scratch_task106_einsum.py`. Surgical rewrite of the banked net; downstream (Concat gather DATA
= [9 cells, 255], the 1 Where 2-way size select, GatherElements, re-onehot, Pad->output) is
BYTE-IDENTICAL. Front swapped: Slice crop [1,10,3,3] f32 (360B) + ArgMax i64 (72B) ->
Einsum('nchw,c,Hh,Ww->nHW', input, arange(10), eye3x30, eye3x30) -> [1,3,3] f32 (36B) -> Cast
u8 -> Reshape [1,1,3,3]. sum_c c*onehot == ArgMax color for one-hot (0/266 mismatch). Shared
eye[3,30] selects rows/cols 0,1,2 (top-left 3x3 crop). cost 873 = params 221 + mem 652.

NO index lever: task106 has a SINGLE Where (2-way), already minimal (Gather of a [2,36] table
would cost MORE). This is the SAME value-plane lever as task114 (same crop, same eye/arange).

## Reusable: the EINSUM-VALUE-PLANE swap (cf task114) for any net that does
`Slice(input)->[1,10,N,N] f32 -> ArgMax(axis=1) -> color plane`: replace with
Einsum(input, arange(10), eyeN, eyeN) -> [1,N,N] f32 -> Cast u8. Kills the fat f32 crop +
the i64 ArgMax; costs one shared eye[N,30] (N*30 params) + arange(10). Net win when the crop
(40*N^2 bytes f32) >> the eye params. Finder: scan work/best for Slice-of-input feeding ArgMax.

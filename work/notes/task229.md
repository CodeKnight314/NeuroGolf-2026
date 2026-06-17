# task229 — keep most-frequent colour, recolor all others to 5 (DRY @773, merge-locked)

claude-derive 2026-06-14. Rule cracked; cheap already (773) + merge-locked -> DRY, not built.

## Rule (numpy-checked on train+test)
Small fixed grids (3x3 seen). The most-frequent non-bg colour STAYS; ALL other non-bg colours
-> 5; bg stays. Many-to-one (multiple colours collapse to 5) -> NOT a channel permutation.

## Why floored: same f32-locked channel-MERGE as task267 — out[5] = sum of several input
channels needs a (10,10) f32 Einsum/Conv weight (must match f32 input dtype). At cost 773 the
W-chain (~3 (10,10) f32 @400B + helpers) already meets/exceeds current. No cheap recolour win.
The "most-frequent stays" selector is a max-count argmax over channels (doable) but the merge
is the floor. Skip unless a sub-700 idea appears.


## r219 WIN -- Einsum-crop fold (Slice(input)->Conv[1,10,1,1] -> one cropped Einsum). 773->547, +0.346, claude-derive.
`generic_einsum_crop.py 229`. The old net cropped input to [1,10,Gh,Gw] f32 (the fat crop that
dominated cost) just to feed a 1x1 arange Conv that collapsed the 10 channels to a color plane.
Folded crop+collapse into ONE op: `Einsum('nchw,c,Hh,Ww->nHW', input, convweights, eye, eye)`
-> [1,Gh,Gw] -> Reshape to the old conv-output name; ALL downstream byte-identical. Kills the
10*Gh*Gw*4 B crop for ~Gh*30 eye params. See findings.md 2026-06-16 (the EINSUM-CROP FOLD).
FLOORED for this lever. Function byte-identical -> hidden-safe.
# task112 — 4-fold reflection about a 2x2 anchor (kaleidoscope)

**Cost 24978 -> 16758 (+0.40, claude-derive, f16->u8 dtype golf). 266/266 exact.**
(History: 43900 -> 25401 structural golf, later -> 24978, now -> 16758.)
Build: `scratch_task112_u8.py` (edits work/best/task112.onnx in place).

## Rule (numpy-verified 266/266, 0 conflicts)
Same-size. Input = one shape (a single colour) in one quadrant + a 2x2 block of colour 3 (the
anchor). Output reflects the shape into all 4 quadrants about the anchor centre. Anchor maps to
itself.  r' = (2*R0+1) - r, c' = (2*C0+1) - c;  out[r,c] = max(in[r,c],in[r,c'],in[r',c],in[r',c']),
reflections off the 30-canvas -> 0, masked to in-grid.

## Construction (value+1 plane, two Gather-reflects + two max-Wheres)
Vp = Conv(input, arange[1..10]) f32 = value+1 (bg=1, shape/anchor=colour+1, off-grid=0). Anchor
C0/R0 via Equal(Vp==4)+ReduceMax+ArgMax. Reflected index idx=S-iota guarded to a ZERO PAD lane
(M=30) so ONE Gather on the padded plane reflects AND zeroes off-canvas. Two sequential maxes via
Where(Greater(a,b),a,b) [f16 elementwise Max unsupported locally]. Where(Vf>0.5, outV, 0) masks to
in-grid (reuses the bool, no ingrid cast). Equal(., palette[1..10]) -> output (off-grid 0 = free
sentinel below palette range).

## The +0.40 golf: f16 -> u8 on every value plane (the OLD 'floor ~25K' was WRONG about the lever)
The prior note claimed floor ~25K because each reflection is a full (1,1,30,30) Gather + Where and
reflections aren't separable. TRUE for STRUCTURE — but the lever was DTYPE. Every work plane
(t14,t42,t43,t45,t46,t47,t49,t51 + t17) holds INTEGER values 0..10, and EVERY op on them is u8-safe
(Pad/Gather/Greater/Where-as-max/Equal/ReduceMax/ArgMax); the only arithmetic (Mul/Add/Sub) is on
the int64 INDICES, a separate chain. Flipped the two Cast `to` f16->u8 + recolored 3 consts
(palette/==4/fill-0) to u8; everything downstream inherits u8. 9 planes 1800/1860 -> 900/930 =
-8220B. t13 stays f32 (Conv of f32 input). No crop possible (grid is 30x30 full-frame).

## Hidden-set assumptions (unchanged)
Anchor ALWAYS exactly a 2x2 colour-3 block (266/266), exactly one; shape single colour != bg;
4 reflection preimages never CONFLICT (0/266 so max==OR is exact); off-[0,29]=off-grid=0.

## Reusable (-> findings.md)
FULL-FRAME (30x30, uncroppable) net whose top tensors are f16 (1,1,30,30) integer VALUE planes
joined ONLY by data-movement+compare+select ops (no float arithmetic on the planes) -> cast the
whole chain f16->u8, halving each plane. The full-frame cousin of the value-plane collapse: when
you can't crop, the lever is per-plane DTYPE. ORT u8 kernels confirmed for Where/Greater/Gather/
ReduceMax/ArgMax/Pad/Equal.

# task174 — crop the mirror-symmetric blob v2 (cost 14895 -> 9539, +0.45)

Rule: three blobs on 10x10; output = bbox crop of the H-mirror-symmetric
one. Winner: per-row first moment on bbox centerline,
sum|2*rowmom - rowcnt*(c0+c1)| == 0 (exact & unique 266/266).

v2 over the GridSample build: rowmom = ONE MatMul(input, iota (30,1)) — 30
params, replaces the (10,1,1,30) depthwise Conv (300 params); rowprof
derived from rowcnt (Greater) instead of a second ReduceMax profile; crop
via dynamic 3-axis Slice [winner-ch, r0, c0] (256B — channel is already a
0/1 mask, no value plane); Equal palette at 8x8 + bool-Pad free output
replaces GridSample grid + Pad. Params 103, memory 9436.

## r205 WIN — CROP-FRONT the two LINEAR input-readers (9539 -> 7438, +0.2488) [claude-derive]
`scratch_task174_cropfront.py`. Two [1,10,30,1] f32 planes (1200B ea) whose SOLE consumer is a
row-Slice to [1,10,10,1] folded into one Einsum each:
  t21 = ReduceSum(input, W) -> Slice rows[0:10]      => t22 = Einsum('nchw,hp,q->ncpq',  input, crop_h, ones1)
  t23 = MatMul(input, arange30[30,1]) -> Slice[0:10] => t24 = Einsum('nchw,w,hp,q->ncpq', input, i4vec, crop_h, ones1)
crop_h=eye(30,10) SHARED both; i4vec=arange(30); ones1=[1.0]. KEY TRICK: the [1] dummy operand
`q` makes the Einsum output [1,10,10,1] DIRECTLY (no Reshape intermediate) — so eliminating t21+t23
(2400B) costs nothing back. Byte-identical (rows already committed to 0:10 by the banked Slice;
out-of-row input is summed away). t25=ReduceMax(input over H)->Slice cols is MAX-LOCKED (slicing
input-W first materializes a 3000B slice = worse) — LEFT untouched. Downstream UNTOUCHED. Floored
now: t25 (1200B Max-locked f32 reader) + t85 bool [1,10,8,8] + the [1,10,10,1] derivative planes;
downstream f32 is demote-coupled (input-recontraction). See findings r205.

## r217 — t28 bool->f16 crumb (+0.027) + CONSTRUCTION FLOOR reached [claude-derive]
`scratch_task174_t28f16.py`. t28 = Cast(t27 bool -> f32) [1,10,10,1] (400B), consumed ONLY by
the two ArgMax t31/t32 (axis=2). Cast bool->f16 instead (200B) — values are 0/1 (exact in f16),
ArgMax byte-identical. 7438->7238, 266/266. REUSABLE MICRO-LEVER: **ORT HAS an f16 ArgMax kernel**
— always Cast bool->f16 (not f32) when the cast's sole purpose is to feed ArgMax (halves the plane).

**FLOOR REACHED — do NOT re-pass for dtype/crop/tail (only sub-0.05 crumbs remain):**
- t25 [1,10,1,30] f32 1200B = ReduceMax(input,axis=H) = column-presence reader; Max-LOCKED
  (slicing input-W first -> 3000B = worse) + f32-input-reader (downcast trap). FLOORED.
- t22/t24 [1,10,10,1] f32 (Einsum 'nchw,hp,q'/'nchw,w,hp,q' read f32 input) = input-recontraction
  WALL, can't be f16 (Einsum output dtype = f32 input). Their downstream products t38/t39/t40/t41
  are dtype-COUPLED (Mul/Sub need matching dtype) AND the symmetry score can exceed 2048 -> demote
  is net-negative (casting the locked f32 readers ADDS planes) AND f16-risky. FLOORED.
- t68 [1,1,8,8] f32 256B = Slice(input) crop = input-reader, small. FLOORED.
- t85 [1,10,8,8] bool 640B = re-onehot Equal(t84,palette); tail-collapse (Pad value->30x30 then
  Equal) costs 900B(u8)/1800B(f16) > 640B at this small 8x8 crop -> BACKFIRES. OneHot-fold N/A
  (re-onehot is by VALUE vs arbitrary palette, not by index). FLOORED.
- t26 [1,10,1,10] f32 400B = Slice(t25 f32) -> f32-locked. FLOORED.

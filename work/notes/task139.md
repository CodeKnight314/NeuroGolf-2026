# task139 — bbox fill (cost 2299, was 3630, +0.46) [claude-derive]

Rule: 9x9 grids (ALWAYS 9x9), 2-8 small 4-shapes with bboxes <= 3x3; zeros
inside each shape's bounding box become 7. 265/265.

Key reduction: bbox membership == "a 4 within +-2 in the row AND a 4 within
+-2 in the column" — exact because components span every row/col of their
bbox (connectivity) and bboxes are <= 3 wide. Two 1-D MaxPools (1x5 / 5x1,
pads 2) on the ch4 slice, Mul, then nested f16 Wheres (4 over 7 over 0).
Fixed grid size -> NO sentinels, no N read. Equal palette at 9x9 (810B,
beats f16-Pad finish at K<14) + free bool-Pad output. 31 params.

## r167 WIN — u8 FULL-CHAIN (2299 -> 1813, +0.237, claude-derive). 265/265 exact.
`scratch_task139_u8value.py`. The whole net post-Slice is {0,1} masks + a [0,7] recolor plane (all
u8-safe). NO hard locks at all (MaxPool/Mul/Greater/Where/Equal/Pad — every op has a u8 kernel).
Flip Cast(t9->t10) to=UINT8; convert all 6 f16 tensors (t10/t11/t12/t13/t16/t17 @162B) -> u8;
consts i3 0.5->u8 0 (Greater(int,0)==Greater(int,0.5) on {0,1}), i4/i5/i6/palette -> u8. u8 Mul
needs opset>=14 (bumped). Save 486B. **META-LESSON: the chain-trace EV (which follows only the
VALUE path) UNDER-counted this at +0.07 — but the MASKS (t10-t13, MaxPool/Mul chain) are u8-able
too (all have u8 kernels), giving the real +0.237. TRUST scan_dtype's recF16 (it counts masks) as
the EV; use the chain-trace ONLY to detect a lock ON the value path (over-count).** Hidden-safe.

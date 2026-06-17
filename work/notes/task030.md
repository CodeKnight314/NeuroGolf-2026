# task030 — vertical piece-alignment (LLM-built, claude-derive golf)

Rule (inferred from net): pieces of colors 1,2,4 at different vertical offsets
on a 10x10 grid; align colors 2 & 4 down/up to color-1's top row (top1) via a
per-channel row-shift MatMul; channel 0 (background) = union(all) - painted.
Output one-hot at aligned positions. Verified 266/266.

## claude-derive WIN 6134 -> 5626 (+0.086). scratch_task030_dropidentity.py
The LLM emitted a DEAD identity shift for the reference channel 1:
  delta1 = Sub(top1, top1)        # structurally 0 (same tensor minus itself)
  Sb1    = Equal(DIFF, delta1)    # = identity matrix
  Sf1    = Cast(Sb1)              # identity
  outp1  = MatMul(Sf1, ch1f)      # == ch1f
Replaced outp1 -> ch1f everywhere (painted Sum, out5 Concat) and deleted the
Sub/Equal/Cast/MatMul chain (delta1+Sb1+Sf1+outp1 = 508B). Provably exact.

## Remaining floor intel (for next pass)
- Four f32 channel slices ch0/ch1/ch2/ch4 [1,1,10,10]=400B each (1600B) are
  LOCKED f32: Slice(f32 input)->f32; cast-after keeps both, full-input-cast=18KB.
- out5 [1,5,10,10] f16=1000B locked: needs 5 ch (zero ch3 sits between ch2/ch4);
  can't u8 it (out0=inside-painted can go NEGATIVE -> unsigned wraps).
- Shift blocks for ch2/ch4 are real (non-zero delta). No more dead code.
Likely near floor now (~5.6K); peers in scale_or_tile reach ~1-2K but are simpler.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 5626→5446 (+0.033 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 17).
- ops: Castx7, Slicex4, ReduceMaxx3, Subx3, ArgMaxx2, Equalx2, MatMulx2, Sumx2, Wherex1, ReduceMinx1
- working mem by dtype: f16:3260B, f32:1600B, bool:210B, i64:120B
- dominant tensor: out5 [1, 5, 10, 10] f16 (1000B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=5; reduction-based feature extraction

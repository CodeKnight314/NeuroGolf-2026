# task004 — value-plane rebuild (opset-10 migration + occupancy correction)

Rule: crop input to top-left 16×16, all 10 channels (bbox-crop family).
Old net: `Slice(input)->input_crop (1,10,16,16) f32` = 10240B input-coupling floor, fed to Cast.
Rebuild (valueplane2.py): replace the slice with
  V = Einsum('nchw,c,Hh,Ww->nHW', input, arange10, eye16, eye16) -> (1,1,16,16) value plane,
  occ = Einsum('nchw,Hh,Ww->nHW', input, eye16, eye16) (occupancy: 1 if cell set),
  Vsum = V + occ ; Equal(Vsum, palette[1..10]) -> re-onehot u8 (empty cells V+occ=0 never match).
OCCUPANCY CORRECTION REQUIRED: crop includes channel 0, so empty/out-of-grid cells (V=0)
would collide with true black (color 0); +occ + palette-shift fixes it (2/265 -> 265/265).
OPSET MIGRATION: net was opset 10 with a legacy attr-form Pad{pads,value}; bumped to opset 12
(min for Einsum) and converted the Pad to 3-input form, matching the value const dtype to the
f16 data plane.  29950 -> 29433  (+0.017).  Hidden-set: principled crop, safe.

## tick54 demote — claude-derive 26873→26361 (+0.0192), ready/byte-exact, gated+adopted
vp4_Vhw/occ are f32 Einsum readers (floored). Add→vp4_Vsum f32 [0,10]; Reshape→vp4_V4 f32 1024B;
Equal(V4,pal)→ohb→Cast→Conv. The Vsum→Reshape→Equal sub-chain is integer [0,10] and u8-safe (Conv is
downstream of the bool one-hot). DEMOTE: Cast(Vsum→u8), Reshape u8, Equal vs u8 palette. V4 1024→256B.
CAVEAT: this net emits RAW LOGITS (output range negative), grader thresholds >0.0 — a hand-rolled
`pred.astype(bool)` check FALSELY reports 0/N (treats negatives as True). Trust scorer.evaluate ready /
gate.py (they apply >0.0). Readers cap further wins; net is otherwise floored.

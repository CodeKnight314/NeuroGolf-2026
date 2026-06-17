# task042 — diagonal pair-detect + stamp (cost 8230). TRIAGED FLOORED on cheap levers (r184 claude-derive 2026-06-15).

FIXED 10x10, opset 13 ir 8. Rule: color-3 cells; detect color-3 PAIRS at 3 distances
(s1/s2/s3) along 2 diagonals (main/anti) via 6 Conv pair-kernels; where a pair scores
> threshold, ConvTranspose stamps a color-8 segment between them. Output: color 0 bg,
color 3 preserved, color 8 stamps where pairs detected AND not on a color-3 cell.

## Where the 8230 lives (memprof, per-tensor truth)
- `out10_b` bool [1,10,10,10] = 1000 — the 10-channel one-hot output (Concat of out0/zero/
  out3/out8) before the free Pad-to-30→output. FLOORED: a value-plane+Equal(palette) rebuild
  is NOT cheaper — it just moves the 1000 into a named [1,1,30,30] padded plane (900) + vp10
  (100). Same ~1000. (re-onehot only wins when it COLLAPSES a fat f32/f16 one-hot; this is
  already bool 10ch at 10x10.)
- `m3_f` f32 [1,1,10,10] = 400 — Slice(input ch3). INPUT-READER-F32 FLOOR (input is f32; can't
  demote without a +Cast plane that costs more).
- 6 parallel detector chains (the bulk, ~4600): each is
  Conv→score[9x9 f16 162] → Greater→hit_b[9x9 bool 81] → Cast→hit_h[9x9 f16 162] →
  Pad→hit_pad[11x11 f16 242] → ConvTranspose→stamp[10x10 f16 200] → Greater→stamp_b[bool 100].
  Conv AND ConvTranspose have NO u8 kernel in this ORT → the score/stamp planes are f16-LOCKED.
  Batching the 6 into grouped Conv/ConvT does NOT cut memory (same total element count, just
  fewer named tensors / nodes) — memory = Σ numel×itemsize is invariant to batching.

## Only lever found = SUB-0.05 (not worth a solo bank; batch it with a real win later)
Move the bool→f16 Cast to AFTER the Pad: `hit_b(bool 81) → Pad(bool) → hit_pad_b[11x11 bool 121]
→ Cast→ hit_pad_h[11x11 f16 242] → ConvT`. Eliminates the 6× hit_h[9x9 f16 162], replaces with
6× hit_pad_b[11x11 bool 121]. Net −41B/chain × 6 = −246B → 8230→~7984 → +0.030 pts. Below the
0.05 dry threshold (the scheduler would log it DRY even if adopted) ⇒ NOT built. (Caveat: verify
`pad_one`'s constant value survives a bool Pad — if it pads with 1/True that's meaningful for the
stamp; bool Pad const must be the bool True, not f16 1.0.)

## Verdict
No ≥0.05 cheap (dtype/crop/structural-collapse) win. The 6-way distance×diagonal detect/stamp
structure is inherent to the rule; a cheaper construction would be a genuine algorithmic rebuild,
not dtype golf. Sister-floored this tick: 168/333 (already grid-sized 10x10 f16/u8, no crop room),
005 (r178-cropped; remaining 38x38 t56 asymmetric-pad trim is only +0.024), 388 (var-grid u8 done),
9 (f16 MatMul-core). See [[neurogolf-state-2026-06-10]] FIXED-grid-frontier-mined note.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 8230→6264 (+0.273 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx13, Convx6, Greaterx6, ConvTransposex6, Orx5, Slicex1, Lessx1, Andx1, Padx1, Wherex1
- working mem by dtype: f16:2640B, bool:2510B, f32:400B
- dominant tensor: flip_b [1, 1, 30, 30] bool (900B)
- optimization landed on: low-precision f16 planes; works on ~5x5 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse

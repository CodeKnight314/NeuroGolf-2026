# task358 — periodic cross extension

**Cost 41676 → 12479 (+1.21, claude-derive). 265/265 exact.**

## Rule (numpy-verified 265/265)
Same-size. Input = exactly ONE period of a periodic sequence laid out
as a "+": P contiguous coloured cells on one row-arm and P on one
col-arm, crossing at a centre (P = 3 or 4, same on both arms; all
seed cells are nonzero colours). Output fills the ENTIRE centre row and
centre column with the period-P sequence (phase-anchored to the seed's
left/top edge), background 0 everywhere else.

- `r0 = argmax_row #nonzero-colour`, `c0 = argmax_col #nonzero-colour`
- `P = that max count` (= seed length on each arm)
- `c_lo` = leftmost seed col on row r0, `r_lo` = topmost seed row on col c0
- `out[r0,c] = in[r0, c_lo + ((c-c_lo) mod P)]` for c in-grid
- `out[r,c0] = in[r_lo + ((r-r_lo) mod P), c0]` for r in-grid; else 0.

ArgMax(first-max) of the in-grid presence vector gives c_lo/r_lo
(seed is contiguous so the first True is its left/top edge).

## Construction (12479; all index math on 1-D arm vectors)
1. `Vf = Conv(input, arange(1,11))` → (1,1,30,30) f32 value plane
   (in-grid colour+1, in-grid bg=1, out-of-grid=0). [3600B]
2. presence `nz = Cast(Vf>1.5, f16)` (nonzero-colour mask); rowcount =
   ReduceSum(nz, axis3), colcount = ReduceSum(nz, axis2). r0/c0 =
   ArgMax; P = ReduceMax(rowcount). [nz bool 900 + f16 1800]
3. arm vectors `rv = Vf[r0,:]`, `cv = Vf[:,c0]` via Gather (tiny 30-vec).
4. `c_lo/r_lo = ArgMax(arm>1.5)` (first-max = seed edge).
5. modular index `idx = lo + ((iota-lo) mod P)` (int64 `Mod`,
   Python-style for negative dividend) → periodic Gather of the arm.
6. **One einsum `"ir,ic->rc"`** with U,W = (3,30) places everything,
   no extra 30×30 plane:
   - i=0: `rowmask[r] ⊗ rowpat[c]`  (row arm)
   - i=1: `colpat_noc[r] ⊗ colmask[c]`  (col arm; centre zeroed so the
     row arm supplies it — avoids double count)
   - i=2: `A[r] ⊗ B[c]` where `A=hmask·(1-rowmask)`, `B=wmask·(1-colmask)`
     = the **in-grid background OFF the cross** (the in-grid region is a
     solid HxW rectangle → separable, so it folds into the SAME einsum).
   Vfull = sum of the three rank-1 terms → (30,30) f16. [1800B]
7. `output = Equal(Vfull, arange(1,11))` straight to output (free):
   bg(V=1)→ch0, colour c (V=c+1)→ch_c, out-of-grid(V=0)→all-zero.

Big planes: Vf(3600) + nz_bool(900) + nz_f16(1800) + Vfull(1800) ≈ 8.1K
+ ~4K of tiny 1-D vectors (int64 idx vectors dominate).

## Why this construction
The banked 41676 net worked on full 30×30 planes and materialised a
(1,10,30,30) re-one-hot `eq` (9000B) + 3600B f32 + seven 900B planes.
Doing ALL index math on 1-D (30,) arm vectors and folding the placement
(both arms + the separable background rectangle) into a single
3-term einsum that writes Equal→output leaves only ~3-4 small planes.

## Hidden-set assumptions
- Exactly one full-row + one full-col cross per grid (265/265). Period
  3 or 4, identical on both arms, seed = exactly one contiguous period.
- All seed/pattern cells are nonzero colours (so V≥2 detects them and
  V=1 background re-one-hots to ch0). Centre is on both arms.
- Grid is a solid rectangle anchored at (0,0) (so in-grid mask is
  separable rmask_ig⊗cmask_ig, with rmask_ig=cv>0.5, cmask_ig=rv>0.5).
- Output fills the full in-grid row/col extent; out-of-grid stays 0.

Build: `scratch_task358_cross.py`.

## NEXT-TICK DTYPE LEVERS (audited 2026-06-14, NOT yet attempted — @12419, only 4 passes/1 dry)
Audited the banked net (dump_net 358). Cost 12419, dominated by:
- t11 f32 [1,1,30,30] 3600 — Conv value plane (input coupling, FORCED f32).
- t67 f16 [30,30] 1800 — Einsum('ir,ic->rc') OUTPUT = FLOAT-LOCKED (no u8 einsum). output=Equal(t67,pal).
- t13 f16 [1,1,30,30] 1800 — Cast(Greater(t11)) = a {0,1} OCCUPANCY mask, feeds ReduceSum(t14,t15).
  u8 candidate BUT ReduceSum(u8) kernel UNCONFIRMED in ORT 1.23.2 — probe before trusting (if it works,
  save 900). t12 bool 900 already minimal.
- INDEX CHAIN: t33-t38 i64 [30] (240B ea, ~6 = 1440) from Sub/Mod/Add on ArgMax outputs (t29/t32 i64).
  int32 would halve (240->120, ~720 save) BUT ArgMax ALWAYS emits int64 -> Sub(i2_i32, t29_i64) type-
  clashes -> need explicit Cast t29/t32 i64->i32 (adds 2 tiny planes); int32 Mod/Gather-idx are OK in ORT.
  Net ~+0.06 after the cast tax. Marginal + fiddly.
REALISTIC CEILING ~+0.15 (t13 u8 if ReduceSum-u8 works + int32 idx). Intricate 57-node modular-arith net
— do it with FULL focus, probe ReduceSum-u8 FIRST. Floor is the 3600 f32 value plane + 1800 f16 einsum.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 12419→5220 (+0.867 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 16).
- ops: Castx10, Wherex8, ReduceSumx4, ArgMaxx4, Addx3, Subx3, Equalx3, Convx2, Signx2, ReduceMaxx2
- working mem by dtype: u8:2971B, f32:744B, i16:366B, i32:248B, bool:120B, i64:32B
- dominant tensor: gout [1, 1, 30, 30] u8 (900B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction

## tick70 (claude-derive): 4888 -> 4285 (+0.132) — FIXED-30 -> 21x21 CROP (tick56)
Net ran ALL planes at full 30x30 (gout/base/X u8 dominant) but grids are <=21x20. Cropped to K=21:
only 4 nodes read `input` (tmpg_rsum/tmpg_csum Einsums 'nchw,c->nh|nw', rall/call ReduceSum) + 4 iota
inits (arc/arr/arc16/arr16) are 30-bound; ALL downstream (Where/GatherElements/Mod/Equal) propagates
21 shapes automatically — `base = Where(rinb(1,1,21,1), padc(1,1,1,21), c100)` broadcasts to 21x21.
CHANGES: (1) Einsum (1,30) then **Slice to (1,21)** — NOT an eye[21,30] weight (eye = 630 params that
ate the whole crop saving: first build with eye gained only +0.045; slice-after-einsum gained +0.132).
(2) rall/call ReduceSum (1,1,30,1)/(1,1,1,30) -> Slice to 21. (3) iotas arc/arr/arc16/arr16 + reshape
consts sh_r4/sh_c4 resized to 21. (4) Pad gout (1,1,21,21)->30 with the existing 100 sentinel BEFORE
Equal(K) (100 not in palette 0..9 -> out-of-crop = all-zero one-hot). SAFE: colidx/rowidx (mod-Li shift)
stay <= grid_width-1 <= 19 < 21 so GatherElements in-bounds; K=21 covers max grid 21x20. 265/265.
scratch_task358_crop21.py. KEY LESSON: for tick56 crops, Slice the small reduced output, don't bake an
eye weight — the eye's params can exceed the cropped-plane savings.

# task379 — dot→line cross-rays with 3×3 boxes

**DONE: 71699 → 42008 (+0.53, claude-derive, r71). 266/266 exact.**
Build `scratch_task379_crossrays.py N` (N=canvas). Adopted **N=22**
(covers the hard 20-cap +2 margin). N=20→35727 (+0.70, zero margin,
not taken); N=30→67657 (+0.06, no-crop floor). Grid max-dim caps hard
at 20 (smooth rise 12→20, 68 ex at exactly 20, none above) ⇒ crop safe.

## Rule (numpy-verified 266/266, same-size, palette {0,2,8})
The grid has several full **8-lines** (complete rows OR complete columns
of colour 8 — all examples are purely one orientation) and several single
**2-dots**. Each 2-dot projects perpendicularly onto its nearest 8-line on
each side:
- nearest line **above** AND **below** along the perpendicular axis;
  outside-all-lines → only the one nearest line.
- At each crossing (line, dot-perp-coord): draw a **3×3 box of 8**, centre
  cell → **2**.
- Draw a **2-ray** from the dot to each connected box (inclusive of dot,
  exclusive of the box). Dot between two lines ⇒ ray fills the entire gap
  between the two boxes (the two segments union to the whole interval,
  independent of the dot's exact position). One-sided dot ⇒ ray starts AT
  the dot and runs to the box.

## ONNX-faithful construction (matmul-reach, no cumulative-max needed)
Work on the value plane `V` (Conv(input,arange1..10): out-grid 0, bg 1,
colour2→3, colour8→9), at 30×30 (sizes vary ≤20 in data, hidden ≤30 → no
crop).
- **Orientation-agnostic via transpose-blend**: `hl` = 1 if any full-8-ROW
  exists (else lines are columns). `Vwork = hl·V + (1-hl)·Vᵀ` (rotate so
  lines are always horizontal). Run ONE horizontal solver, then
  `outV = hl·outVwork + (1-hl)·outVworkᵀ` (half the cost of two solvers).
- **Horizontal solver** (lines = full-8 rows):
  - `line[r]` = (count(V==9) in row == in-grid width) & width>0.
  - `cumLine = CumSum(line)`. Segment-equality `sameseg[r,d] =
    (cumLine[r]==cumLine[d])` — this is the barrier mask: dr and r are in
    the same line-free run iff equal cumLine.
  - **Within-segment dot reach via MatMul** (the key trick — sidesteps the
    missing cumulative-max-with-reset op):
    `T[r,d]=(d≤r)&sameseg`, `Tu[r,d]=(d≥r)&sameseg`;
    `DA = (T @ dot)>0` (dot at-or-above in same segment),
    `DB = (Tu @ dot)>0` (at-or-below). Einsum "rd,dc->rc".
  - `downfill = DA & (∃line below: total-cumLine>0) & ¬line[r+1]`,
    `upfill = DB & (∃line above: cumLine-line>0) & ¬line[r-1]`,
    `ray = (downfill|upfill) & in-grid`.
  - `boxCenter[r,c] = line[r] & (DA[r-1,c] | DB[r+1,c])` (dot in the slab
    bordering this line, in this column). `boxRing = Conv3×3(boxCenter)>0`.
  - Compose value plane (priority): ring→9, then ray→3, then centre→3.
- Mask final to original in-grid (`Mul` by `V>0.5`) so box spill off-grid
  and padding → all-zero. Re-one-hot `Equal(outV, [1..10]) → output` (free).

## Hidden-set assumptions
- Lines are full rows OR full columns of colour 8, never both in one grid
  (0/266 mixed). Dots are single colour-2 cells. Boxes are always 3×3.
- 30-canvas (max data dim 20; hidden assumed ≤30). Transpose keeps the
  in-grid rectangle top-left anchored, so orientation-blend is exact.
- f16 counts (line widths, reach sums, cumLine) are small ints, exact.

Build: `scratch_task379_crossrays.py`.

## r129-tick audit (NO LEVER — do not re-dump)
Checked against this tick's Conv-fold/dtype levers: NOT applicable.
- 2 Convs but on DIFFERENT inputs: V4=Conv(input,[1..10]) is ALREADY the folded value+1 plane (r129/r120 trick present); ringc=Conv(bc4,ones33) is a 3x3 box-sum on a derived mask. NOT foldable (Conv-fold needs two linear maps of the SAME input).
- ZERO Add nodes → the r129 "Add-of-two-linear-maps → one weight" fold does not apply.
- Cost = ~10 (22,22) f16 planes from an 8-Where compositing chain (8-lines + 2-dots projection + 3x3 boxes + 2-rays) + forced-f32 value planes (V4 30x30=3600, VN 22x22=1936). Deep 8-Where refactor only; high ORT risk for ~+0.1. SKIP unless a clean compositing collapse is found.

## r165 WIN — u8 VALUE-CHAIN (42008 → 35786, +0.160, claude-derive). 266/266 exact.
The r129 audit flagged the "8-Where compositing chain" as a deep refactor — but it needs NO
refactor, just a DTYPE retype. The 12 value-chain planes (VNf,V,Vt,Vw,oV1,oV2,oVw,oVt,oVf,
oVm,oV4,oVp = 12448B f16) are pure Where/Reshape/Transpose/Pad/Equal (all u8-kernel-safe),
fed by Cast(VN→f16). EVERY Conv/Einsum/CumSum/ReduceSum/ReduceMax sits on the BOOL-MASK side
(dtype-free). range_probe: V/Vw/oV* all int 0..9 → u8-safe.
`scratch_task379_u8value.py`: flip Cast(VN)→UINT8; retype the 12 planes → u8; consts
c9/c3/pal → u8 (u8-only-side). SPLIT dual-use: `half`(0.5) keeps f16 for the 8 float Greaters
+ `half_u8`=0 for M=Greater(V,·)/Mw=Greater(Vw,·) [Greater(int,0)≡Greater(int,0.5)]; `c0`(0)
keeps f16 for T/Tu (Einsum operands) + `c0_u8`=0 for oVm. NO u8 arithmetic on the value chain
→ no opset bump. −6224B. Hidden-safe: dtype-only replica (function-identical incl. hidden).
LESSON (generalize): a Conv/Einsum/CumSum-cored net's VALUE chain is u8-able when those locks
produce only BOOL masks/index reductions, not the value plane itself. Trace output→back: if
every value-plane producer is Where/Reshape/Transpose/Pad/Gather/Add/Mul (u8 kernels) and the
locks feed bool/index branches, flip the entry Cast→u8 + retype the chain (split dual-use consts).

## r198 WIN — CROP-FRONT the "forced-f32" value head (35786 → 32356, +0.10, claude-derive). 266/266 byte-identical.
`scratch_task379_eincrop.py`. The r129 audit called V4 [1,1,30,30] f32 (3600B) + VN [1,1,22,22] f32
(1936B) "forced-f32 value planes" and "NOT foldable" — that was about CONV-FOLD (merging two convs);
it MISSED crop-front. V4 = Conv(input,[1..10]) → Slice → VN[22,22] is the value+1 plane computed at
full 30×30 then cropped. Replace the Conv→Slice→Cast→Reshape chain with ONE 4-operand Einsum
`('bcij,c,ki,lj->kl', input, arange1..10, crop2230, crop2230)` → VN22[22,22] f32, then Cast→u8 V.
Drops V4 (3600) + VN (1936) + VNf entirely; adds VN22 (1936) + one [22,30] crop init reused both axes
(660 params). BYTE-IDENTICAL because the net ALREADY slices to a STATIC 22×22 and the value+1 sum is
exact (one-hot input). **KEY EXTENSION (→findings): crop-front applies to VARIABLE-grid nets that
slice to a STATIC N, not just fixed-grid — the r197 "fixed-grid only" scan missed this whole class.
A "forced-f32 input-reader 30×30 plane" is still crop-frontable when it ONLY feeds a smaller static
slice (compute the slice directly, never materialize 30×30).**
DEMOTE FLOORED (don't retry): vdemote 379 → all 24 f16 planes u8-safe by value BUT cost 32356→40430
(−0.22): the 2 Einsum + Conv + CumSum are no-u8-kernel ISLANDS scattered through the morphology, so
boundary casts cost more than the demote saves. Island-fragmented = demote backfires (matches the
floored-demote verdict). Crop-front is the only lever here.

## r217 — DRY re-look: dtype-floored + already crop-fronted (claude-derive)
Quick audit at 32356. No cheap lever:
- VN22 f32 [22,22] 1936B (biggest tensor) = Einsum('...',input,wconv_vec,crop2230,crop2230) =
  the r199 crop-fronted value-plane input-READER. f32-locked (Einsum output dtype = f32 input);
  sole consumer V=Cast(VN22). Cannot demote (input-recontraction wall). LOCKED.
- ~12 f16 [22,22] planes (968B ea) = the bulk; vdemote f16->u8 already CONFIRMED backfire
  (+0.10->-0.12, islands=2: Einsum+Conv+CumSum have no u8 kernel) — r199/r202 note.
- bool [22,22] planes + oVp u8 [1,1,30,30] already 1-byte floor.
Remaining headroom = hard-class structural rebuild of the ring/dot/diagonal/segment detection DAG.
Don't re-pass for dtype/crop (both done).

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 32356→20802 (+0.442 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 16).
- ops: Castx12, Wherex12, Andx8, MaxPoolx7, Greaterx6, Slicex5, ReduceMaxx5, Padx5, Lessx3, Transposex2
- working mem by dtype: u8:9719B, bool:7381B, f32:3600B
- dominant tensor: lab_f32 [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision u8 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; reduction-based feature extraction

## r-tick EINSUM-CROP value plane — 20802 → 18497 (+0.1174) [claude-derive] `scratch_task379_einsumcrop.py`
The value plane was full-frame: lab_f32=Conv(input,ARANGE)→[1,1,30,30] f32 (3600B); lab_full=Cast→u8
(900B); lab=Slice[0:20,0:20]. Only the 20x20 top-left is used. Replaced with the V1 Einsum-CROP:
  labE = Einsum('nchw,c,ih,jw,q->nqij', input, arange[10], eye(20,30), eye(20,30), ones1[1])
→ [1,1,20,20] f32 (1600B) DIRECTLY (dummy q-operand gives the singleton channel, no Reshape), then
Cast→u8 = lab. The two eye crops share ONE [20,30] init. Dropped lab_f32(3600)+lab_full(900) →
labE(1600)+lab(400); +615 params (eye 600 + arange 10 + ones1). Byte-identical (266/266). NOTE: a
naive Einsum→Reshape→Cast leaves a redundant 1600B f32 Reshape plane — use the dummy-operand Einsum
to emit [1,1,N,N] directly + Cast straight to u8.
## REMAINING: still 18497 (fattest focus net). ~50 working planes [1,1,20,20] u8/bool (already minimal,
1B each) — the cost is their COUNT (directional-fill: 7 MaxPool + 12 Where + 8 And). A further cut
needs collapsing redundant mask planes (algorithm dive), not dtype. labE 1600B f32 is input-coupled floor.

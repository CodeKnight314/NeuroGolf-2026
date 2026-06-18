# task125 — color-6 shapes get a ring + hollow boxes get filled (13416 -> 10001, +0.29, claude-derive)

265/265. `scratch_task125_ringhole.py` -> solved_onnx/task125.onnx. FIXED 15x15, input palette {6,8}.

## Rule (numpy 265/265)
6 = shapes on an 8 background. Output:
- every color-6 shape gets an 8-connected RING of color **3** (a 1-cell dilation, bg cells only),
- hollow rectangular 6-boxes get their INTERIOR filled with color **4** (enclosed bg),
- 6 stays 6; all other bg stays 8.
Priority: 6 > hole(4) > ring(3) > bg(8). Ring is 8-connectivity (dil4 fails 0/265, dil8 = 265/265).

## Build (10001 = 41p + 9960m; opset 14) — input is ALREADY one-hot, grid fixed top-left
- six (1,1,15,15) = **Slice channel 6** of the input, cast f16. **bg = 1 - six** (in-grid every
  cell is 6 or 8, so no need to slice channel 8 — saves a slice+cast).
- enclosure (6 present in all 4 directions) with only 2 CumSums:
  hasL = CumSum(six, W) > 0 ; hasR = **Less(cumW, ReduceSum(six over W))** (still 6s to the right —
  a tiny (1,1,15,1) row-total beats a second full reverse-CumSum plane). Same for U/D on H.
  encl = (hasL&hasR)&(hasU&hasD). hole = encl & bg -> color 4.
- ring = **MaxPool(six, 3x3, pad1)** & bg & ~hole -> color 3.
- value plane f16: **outval = 8 - 2*six - 4*hole - 5*ring** (disjoint masks; Sum of a const-8 scalar
  + 3 negative-scaled masks). Cast uint8.
- re-onehot: Pad(outU, value=**99**) to 30x30, Equal(arange(0,10) uint8) -> free bool output.
  Off-grid 99 matches no channel; color 0 never appears in this palette so uint8 Pad-99 is safe
  (no -1 sentinel / f16 Pad needed -> uint8 padded plane is 900B not 1800B).

## NEW primitive (findings.md): REVERSE-DIRECTION TEST via ReduceSum, not a 2nd CumSum.
"is there a marker still ahead of me in this row/col" = Less(forwardCumSum, rowTotal) where
rowTotal=ReduceSum over that axis. A reverse-CumSum plane (full Q) is replaced by a (1,1,N,1) total
+ a Less. Halves the cost of every "between first and last" / "inside the span" enclosure test.

## HIDDEN-SET: 15x15 fixed; shapes are color-6 on 8-bg; hollow boxes are axis-aligned rectangles
(the 4-direction enclosure test assumes rectangular interiors — true across all 265). Principled.

## r-tick u8-REGION WIN — 10001 → 7526 (+0.2843) [claude-derive]
`scratch_task125_u8region.py`. The whole post-CumSum region ran in f16 (450B/plane) but holds only
0/1 masks and colors {8,6,4,3}. `six` is CumSum/ReduceSum-LOCKED → stays f16. The signed value comp
`8 - 2*six - 4*hole - 5*ring` blocked a naive u8 demote, BUT six/hole/ring are **mutually exclusive**
(hole = encl & ¬six; ring = dil & ¬six & ¬hole), so it is exactly a nested select. Rewrote the region
as bool masks + u8 nested Where:
  six_u8=Cast(six); bgB=Not(Greater(six_u8,0)); holeB=And(encl,bgB); dilU8=MaxPool(six_u8) [u8
  MaxPool kernel verified OK]; ringB=And(And(dilB,bgB),¬holeB);
  outU = Where(sixB,6, Where(holeB,4, Where(ringB,3, 8)))  → u8 directly (drops the outU Cast).
Dropped enclF, bg, the m2/m4/m5/outval signed f16 chain. 11 f16 planes (4950B) → ~12 u8/bool (2700B).
265/265 exact. Floor now: six + cumW/cumH/totW/totH (f16, CumSum/ReduceSum-locked), six32 (900B f32
input slice), padded (900B u8 Pad-to-30). Likely floored for the demote lever.
GENERAL LEVER (findings): a signed `base - Σ kᵢ·maskᵢ` value composition over MUTUALLY-EXCLUSIVE
masks is exactly a u8 nested Where(maskᵢ, colorᵢ, …) — unlocks u8 demote of an otherwise
negative-arithmetic f16 region.

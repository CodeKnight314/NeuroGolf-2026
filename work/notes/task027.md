# Task 027 — u8 output-frame demote (cost 3932 → 3641, +0.077, r-pending)

## Rule (unchanged; net is the banked construction, not re-derived)
Net picks between two rotations of input channel-1 by the sign of a dot-product, then emits a
3-color (0/1/2) one-hot in a 10×10 grid padded to 30×30. Fully function-preserving golf only —
the logic is untouched.

## Architecture (work/best/task027.onnx, opset now 11, ir 10)
- Three `Slice(input)` channel-1 crops `x1 / r99 (180°) / r10` → f32 [1,1,10,10] 400B each.
  These are **input-coupling LOCKED f32** (Slice whose data is the free f32 `input`; casting input
  first = an 18000B plane, casting the slice output = a duplicate). Floor.
- Cast each → f16; `dr=Sub(r99,r10)`, `mr=Mul(x1,dr)`, `od=ReduceSum(mr)` (axes ATTR),
  `sel=Greater(od,0)`, `chosen=Where(sel,r99,r10)`. This chain is **signed** (Sub can go negative)
  → must stay f16 (u8 would underflow). Locked.
- 6 bool ops (Greater/Not/And) → `catb = Concat(ch0b, x1b, predb)` **bool** [1,3,10,10] 300B.

## The demote (this pass)
Tail was `catb(bool 300B) → Cast→ catf(f16 [1,3,10,10] **600B**) → Pad → output`. `catf` is a
pure 0/1 plane (probed min=0 max=1, no NaN) so it only ever feeds `> 0.0`. Changed that one Cast's
target **FLOAT16 → UINT8** (no new plane — catb was already bool, this is the existing single cast)
→ `catf` u8 300B, save 300B. opset-10 Pad rejects u8, so **bumped opset 10 → 11**: Pad `pads`
attr → int64 input `ng_pads`, added u8 scalar `ng_padval=0`, kept `mode='constant'`. ReduceSum
stays axes-ATTR at opset 11 (the attr→input change is opset 13), so the bump touches only Pad.
Graph `output` dtype declared UINT8. Net +9 params (pads/val inits), −300B memory → 3641.

## Hidden-set safety
Byte-identical on all 265 train+test+arc-gen. u8 0/1 thresholds `> 0.0` exactly as f16 0/1. This is
a pure dtype rewrite of the output frame — no logic change → hidden-safe.

## Floor / no further win
Every other f16 plane is on the signed Sub/Mul/ReduceSum chain (`dr/mr/chosen/od`) → locked f16.
The three input slices are input-coupling-locked f32. `catf`→u8 was the only demote. T27 is now at
its dtype floor for this construction.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 3641→2463 (+0.391 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Andx5, Slicex3, Castx3, Notx3, Padx2, ReduceSumx2, Orx2, Greaterx1, Concatx1
- working mem by dtype: bool:1623B, f16:404B, f32:400B
- dominant tensor: m_f32 [1, 1, 10, 10] f32 (400B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; reduction-based feature extraction

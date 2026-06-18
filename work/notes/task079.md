# task079 — most-frequent 3×3 stamp motif

**DONE: 21383 → 14709 (+0.37, claude-derive, r74). 266/266 exact.**
Build `scratch_task079_motif.py`. Fixed 14×14 in → 3×3 out.

## Rule (numpy/ORT-verified 266/266, fixed 14×14, full palette)
The grid holds several scattered **isolated 3×3 monochrome stamps** (each a shape
in one colour, sitting in empty surroundings). Output (3×3) = the stamp **pattern
that occurs MOST often**, rendered in its own colour. (Winner is by stamp COUNT,
not cell count — shapes have differing cell counts, so cell-count ArgMax is wrong:
220/266. Ties broken toward the lower colour index.)

## ONNX construction (per-colour isolated-cluster conv + histogram + V-crop)
Recreates the banked opset-10 net's algorithm but f16 + cropped (old net wasted
full-30×30 f32 planes: v7 7056B, v24 3600B).
- **Einsum-crop** V plane to (1,1,14,14) f16 (colour+1), no 30×30 intermediate.
- **Isolated-cluster detector kernel** (5×5): +1 on the centre 3×3, −9 on the
  16-cell ring. Conv on a colour mask = (#same-colour cells in centre 3×3) −
  9·(#in ring). It is >0 ONLY at a window exactly centred on an isolated cluster
  (any shift moves a cell into the ring → ≤0). So **one peak per stamp**.
- **MUST be GROUPED (group=9) over the 9 colour planes** — `Equal(V, [2..10])` →
  (1,9,14,14). A single binary (any-colour) conv MERGES adjacent different-colour
  stamps (their cells fall in each other's ring and suppress the peak → undercount;
  this fails the one dense example). Per-colour rings only count same-colour cells.
- `Greater(conv,0.5)` → peaks; `ReduceSum` over space per channel → per-colour
  counts; `ArgMax` over the 9 channels → winning colour wc.
- Locate top-most/left-most peak of channel wc (ReduceMax-cols→ArgMax row r0,
  Gather row→ArgMax col c0). With pad=1, the 12×12 peak index == the stamp's
  input top-left, so crop V[r0:r0+3, c0:c0+3] (Gather rows+cols, V-domain → no fat
  10-channel Gather). `Equal(Vcrop, [1..10])` → (1,10,3,3); Pad → output.

## Hidden-set assumptions
- Always 14×14 in, 3×3 out (matches the banked net's 14-slice). Stamps are 3×3,
  monochrome, isolated within their own colour. A unique most-frequent motif exists
  (ties → lower colour index, same as the old net's ArgMax). Output stamp's bbox
  top-left = its top-most/left-most peak (every 3×3 shape has a cell in its top row).

## Reusable trick (added to findings.md)
GROUPED isolated-cluster conv (+1 centre / −9 ring) = one peak per isolated blob,
PER COLOUR. Count peaks per channel = object count by colour. Cheaper than it looks
when the per-colour planes come from `Equal(Vplane, colour+1)` in f16, not a f32
10-channel slice.

Build: `scratch_task079_motif.py`.

## tick82 — FLOOR ANALYSIS (dry). cost 14709. Big planes Mcf (1,9,14,14) f16 3528B, conv9/p9f
(1,9,12,12) f16 2592B each: Mcf is the float Cast feeding a grouped Conv (per-color 5x5 pattern count),
conv9 is Conv output, p9f feeds ReduceSum -> ALL float-locked (u8 Conv/ReduceSum unimplemented). The
9-channel one-hot separation is inherent to per-color pattern counting. High slack (2.56) illusory.

## Pass (claude-derive): 14709 -> 14266 (+0.0306), 266/266
Value-plane u8 demote: Vef/V/Vr/Vc carry integer colors (0..10) through a pure Equal/Gather
chain -> all u8-safe. Cast(Ve f32->u8) [was f16]; Equal vs u8 palettes (pal9_u8/pal_u8).
Build: scratch_task079_valu8.py.
FLOORED REMAINDER: Mcf(3528) + conv9(2592) are Conv input/output = float-only (no u8 Conv
kernel), irreducible. p9f(2592) feeds ReduceSum which has NO u8 kernel locally (verified),
so it can't demote to u8 (i32 works but is 4B > f16 2B = worse). Net is now near-floored.

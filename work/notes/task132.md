# task132 — per-colour bounding-box fill

**DTYPE GOLF: 15163 → 12029 (+0.231, claude-derive, r142-pending). 267/267 exact.**
Build `scratch_task132_f16.py`. Two levers on the EXISTING construction (verbatim):
1. f16 the row/col PRESENCE branches. rowpresR/colpresR = ReduceMax(input) are input-coupling
   f32 (locked) — cast each ONCE to f16, then all downstream (Slice/Mul/span/fill + rowany/
   colany/ingf) is f16; values are ints 0..14 or {0,1} ⇒ f16-exact. (valp/masked were already
   f16 in the baseline; the win was the PRESENCE branches, which were still f32.)
2. ONE-HOT OUTPUT COLLAPSE. Baseline ended oh = Equal(masked4 f16, pal) → bool [1,10,15,15]
   2250, then Pad(oh) → output. The 10-channel Equal expanded BEFORE the pad. Pad the single
   u8 VALUE plane then Equal AFTER: mvu8 = Cast(masked4,u8); mpad = Pad(mvu8, sent 200)
   [1,1,30,30] u8 900; output = Equal(mpad, pal_u8) (free). oh 2250 → 225+900. Sentinel
   changed −1 → 99 (Where value) so the f16→u8 Cast is clean (no negative-wrap); 99 & 200
   both dodge palette {0..9}, byte-identical.

**PRIOR: 29458 → 15164 (+0.66, claude-derive, r81). 267/267 exact.**
Build `scratch_task132_bbox.py`. Max size 15×15, 1–2 colours each, bboxes disjoint. (Phantom-dry.)

## Rule (numpy-verified 267/267)
Each non-zero colour appears as a few (1–2) marker cells. Fill that colour's axis-aligned
**bounding box** with the colour. Bounding boxes never overlap. Background (0) = in-grid
cells covered by no box. Out-of-grid → all-zero.

## ONNX construction (separable row/col ranges + Einsum contract — 15164)
Fully separable — never materialises a 10-channel 2-D plane:
- per-row presence `rowpres = ReduceMax(input, axis=W)` (1,10,30,1), cropped to N=15, ×chmask
  (zero channel 0); same for `colpres` (axis=H).
- per-channel **row range** without ReduceMin: `rmax = ReduceMax(iotaR·rowpres)`,
  `rmin = (N−1) − ReduceMax(revR·rowpres)` where revR = (N−1)−iotaR. (Reversed-iota max gives
  the min present index — avoids the +∞-sentinel ReduceMin.) `rowfill = GE(iotaR,rmin) &
  LE(iotaR,rmax)` (1,10,N,1). Same → colfill (1,10,1,N).
- **value plane** = `sum_k k·rowfill_k(r)·colfill_k(c)` done as
  `Einsum("akr,akc->arc", rfk, cfk)` with rfk = rowfill·kweight — the Einsum contracts the
  channel axis k directly, so no (1,10,N,N) intermediate. Disjoint boxes ⇒ ≤1 term nonzero,
  so the sum IS the colour. (1,N,N) f16.
- in-grid mask = `rowany(r) & colany(c)` where rowany = ReduceMax over channels of rowpres
  (incl background). `Where(ingrid, valp, −1)`; Equal vs palette; Pad 15→30.

## Hidden-set assumptions
- Bboxes disjoint (verified: 0 overlaps in 267) — the Einsum sum-contract REQUIRES this
  (overlap would sum two colours). Max grid 15×15 (crop N=15). 1–2 colours per grid but the
  net handles any count of non-zero colours generally.

## Reusable trick (added to findings.md)
SEPARABLE BBOX FILL: a per-colour bounding-box fill is rank-1 per channel —
`rowfill_k(r) & colfill_k(c)` — so compute the two 1-D ranges and contract the channel axis
with `Einsum("akr,akc->arc")` to get the value plane WITHOUT any (1,10,N,N) tensor. Only
valid when boxes are disjoint (sum-contract = OR for one-hot). MIN-INDEX VIA REVERSED-IOTA:
`min present index = (N−1) − ReduceMax((N−1−iota)·presence)` — gets a masked min using only
ReduceMax, dodging the +∞-sentinel ReduceMin. BBOX RANGE: rmax = ReduceMax(iota·presence).

Build: `scratch_task132_bbox.py`.

## r168 WIN — u8 PRESENCE+COORD+VALUE CHAIN (12029 → 9374, +0.2494, claude-derive). 267/267 exact.
`scratch_task132_u8.py`. NON-wall; dtype-only replica. The ONLY no-u8-kernel op is the single
Einsum valp=Einsum(rfk,cfk) "akr,akc->arc". Everything else (ReduceMax x8 [the rmm/rmax/cmm are
ReduceMax NOT Min!], Mul, Slice, Sub, GE/LE, And, Where, Greater, Pad, Equal) has a u8 kernel.
- KEEP f32: rowpresR/colpresR = ReduceMax(f32 input) (input-coupling locked).
- KEEP f16 (Einsum island): rff, cff, rfk0, rfk, cfk, valp + const kw (Mul operand of rff).
- u8: presence chain (rowpresRh/colpresRh = Cast(rowpresR->u8) since {0,1}; rowpres0/colpres0/
  rowpres/colpres), coord chain (rmul/rmax/rrev/rmm/rmin + col twins, non-neg ints <=14),
  "any" chain (rowanyR/rowany0/rowany/col twins/ingf {0,1}), value tail (INSERT valp_u8=
  Cast(valp->u8) [valp in 0..9]; masked=Where(ingrid,valp_u8,c99); mv4). DROP redundant
  mvu8=Cast(mv4->u8) -> Pad reads mv4 directly (saves another 225B).
- consts->u8: chmask, iotaR/revR/iotaC/revC, Nm1(14), c99(99), **half16 0.5->0** (integer-
  equiv: Greater(ingf in {0,1}, 0.5)==Greater(ingf, 0)). kw STAYS f16 (Einsum island).
LESSON: a SINGLE Einsum/Conv lock does NOT block u8 — isolate it as a small f16 ISLAND (cast
its float operands' bool ancestors to f16 only at the Cast(bool->f16) boundary; cast its output
back to u8 with one Cast). All the surrounding ReduceMax/Mul/coord/presence/value mass goes u8.

# task209 — legend scale-stamp into 4-marked region (SOLVED r42: 113834 -> 33590, +1.22)
Input: EXACTLY four 4-cells (legend never contains 4) at the corners of
a region; outside it a legend pattern (<= 3x5, multi-comp ok); inside
the region a PARTIAL rendering of the legend scaled by s in {2,3,4}
(arbitrary subset of legend cells as s x s blocks). Output = region
cropped, corners kept 4, FULL scaled legend painted at the anchor.

MATCH (closed-form, 266/266; full-search ref /tmp/ng/solve209.py):
4 probes of in-region nonzero (corners excluded): P1 lex-min (r,c) —
top-left cell of its block -> sub-offset (0,0); P2 lex-min (c,r), sub
(0,0); P3 lex-max (r,c), sub (s-1,s-1); P4 lex-max (c,r), sub
(s-1,s-1). For each s: e_k = (P_k - P1 - sub)/s must be integer and
legend(li + e_kr, lj + e_kc) == color(P_k); candidates (li,lj) =
Equal(legend, C1) ANDed with the 3 shifted-equality masks; take lex-
first; first valid s wins (resolves the 4 multi-solution examples).
Lex-first-occurrence alone = 236/266; +s-search = 253; probes = 266.

ONNX (33590 = 1573p + 32117m, opset 14, 20x20 crop; all f16 after the
value einsum — f16 division by 3 is safe: quotient gaps 1/3 >> eps):
- region bbox = min/max row/col of (V==4) score-reduces; in/out masks
  from iota comparisons; legend bbox likewise on outside-nonzero.
- legend = 6x6 value window double-Gathered from outside-masked V at
  (lr0,lc0), masked by dynamic LH/LW. Probe colors gathered from FULL
  V pad (not the outside-masked one — that bug gives C=0 and the
  candidate mask matches empty cells).
- per-s branch (3 static): scalar divisibility Equal(Floor(e),e) +
  dynamic-shift Equal masks on the 6x6 window (tiny tensors);
  candidate lex-min via 8r+c score; nested scalar Where selects.
- paint: idx = Floor((iota + r0 - ar)/s), OOR->sentinel, double Gather
  of padded legend -> (1,1,20,20); corners/extent from iota vs scalars;
  V+1 * extent, Pad 30, Equal pal+1 free output.
Hidden assumptions: grids <= 20x20, legend <= 3x5 (6x6 window), s in
{2,3,4}, exactly four 4s. Scratch: scratch_task209_legend.py.

## 2026-06-16 u8 output-frame demote (-> 32984, r218) [claude-derive]
Output frame Cast-before-Pad (generic_u8frame.py): value plane `t480` (integer, range-probed,
<256) -> Cast u8 -> Pad u8 (1800B->900B) -> Equal(u8 palette) -> output. Byte-exact,
function-preserving (hidden-SAFE even if WALL). Value path ['Div', 'Einsum', 'Floor', 'Min']-locked
(no u8 kernel) -> FLOORED for further dtype at 32984. The value-path lock does NOT block the
frame; a prior value-path DRY audit (if any) is orthogonal.

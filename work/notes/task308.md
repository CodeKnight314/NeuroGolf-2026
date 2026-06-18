# task308 — rect/diamond symmetric-marker overlay (21799 -> 14685, +0.395, claude-derive)

7x7 fixed output window (k = max bbox span, observed up to 7), padded to 30. 266/266.
NOT in canon yet (best-only); byte-exact dtype golf of the verified-baseline construction,
so hidden-correct (only dtypes + output path changed). ADOPTED r142-pending.

## CORRECTION to prior triage (below): two dry passes (harness-llm, golfsearch) + a v2
"overlay" rewrite (19629, only +0.11, riskier 20-canvas). All three tried to RE-DERIVE /
restructure the rule. The real lever was pure DTYPE on the EXISTING construction — keep every
node, retype. Same lesson as task61/137/138: a "floored" park measured the rule, not dtype.

## RULE (unchanged, 266/266): uniform bg (ArgMax of channel pixel-counts) + sparse noise;
each noise colour's cells form a 4-fold-symmetric pattern (rect frame OR diamond) inside ONE
k x k block, k = max bbox span over colours = output size. rect vs diamond decided per colour
by #cells in the bbox top row (>1.5 => rect). Output = overlay of all colours' stamps at the
shared k-window, uncovered in-window cells -> bg. Stamps via |row-R|==rad_r & |col-R|==rad_c
(rect frame) or the two centre lines (diamond).

## BUILD (14685; opset 14 ir 7) — dtype golf, construction VERBATIM (scratch_task308_f16.py)
Three dtype zones, bridged by BOOL masks (Greater/Equal/LessOrEqual outputs are dtype-free):
1. COUNT branch stays **f32** — the 3 ReduceSum(`input`) outputs (chan_count, row_count_all,
   col_count_all) are input-coupling (casting input would add an [1,10,30,30] plane). Kept
   f32: row_count, top_row_count_img, top_row_count. ONE5=1.5 f32 (rect test).
2. COORDINATE+PATTERN branch -> **f16**. It starts from coord consts (ROW30/COL30/ROW7/COL7)
   selected by BOOL masks, so f16-ing just the consts makes the whole branch f16 with NO
   bridge cast. Coords 0..29 and radii rh/2 (half-integers) are f16-exact; BIG=99/NEG=-99
   fit f16. row_for_min/max + col_for_min/max (1200->600 each), rmin..R, dr/dc/adr/adc.
3. MARK plane -> **u8**: mark_f=Cast(mark_b,u8); any_mark_f=ReduceMax(mark_f u8) (ORT-OK);
   any_mark_b=Greater(any_mark_f u8, 0u8). (1960 f32 -> 490 u8.)

Two structural trims (still byte-exact):
- **col_count restructured away**: col_has_b = And(Greater(col_count_all,0), not_bg) — drops
  the [1,10,1,30] f32 col_count entirely (-900). (row_count kept: top_row_count needs the
  actual per-row count value.)
- **out7 Cast(bool->f32) DROPPED**: opset-14 Pad takes BOOL directly (the cast only existed
  for opset-10 Pad with no bool kernel). output = Pad(out7_b bool, pads, False). -1960.
  CONFIRMED: ORT 1.23.2 runs bool Pad fine (first in-repo bool-Pad; task061 used u8 Pad).

## WHY +0.4 not more: the [1,10,7,7] BOOL pattern stamps (10 tensors x 490 = 4900) are
already 1B and inherent to the per-colour rect/diamond construction; the f32 count branch
(~4880) is input-coupling-locked. Near the floor for this construction.

## GENERIC LEVERS (-> findings.md): (a) bool Pad works at opset 14 — a trailing
Cast(bool->f32) before Pad is pure waste, drop it. (b) A net's coordinate/geometry branch
can be f16-ed INDEPENDENTLY of an input-coupling f32 count branch when the two are bridged
only by bool masks — retype just the coord consts, no bridge cast. (c) {0,1} mark planes
feeding ReduceMax -> u8.

## HIDDEN-SET: symmetric-marker overlay, byte-identical to the verified baseline net (dtype/
output-path only). Safe.

---
## ARCHIVE — prior handoffs (superseded; the overlay rewrite was abandoned for dtype golf)
### 2026-06-12 redesign HANDOFF (specced, not built; est ~16.5K, +0.29)
Overlay-from-scratch sketch: VP einsum value plane + f16; presence P/Q; rmin/rmax via
Where(Pb,±iota,-100)+ReduceMax; k=masked max span; anchors=(rmin+rmax-k+1)/2; batched
Gather/GatherElements reads; VN=einsum("uij,u->ij"); uncovered->bg; Equal+bool-Pad.
### 2026-06-12 v2 built but NOT adopted (19629 vs 21799, only +0.11)
scratch_task308_overlay.py works (window 7, canvas 20); +0.11 not worth the 20-canvas
hidden risk. The dtype golf above (keep the ORIGINAL construction) beat it cleanly at +0.395.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 14685→9393 (+0.447 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Andx10, Wherex8, Castx8, Equalx6, Greaterx4, ReduceMaxx4, Subx4, ReduceMinx3, Mulx3, ReduceL1x2
- working mem by dtype: bool:4096B, f32:3000B, u8:1879B, i32:276B, i64:8B
- dominant tensor: row_count_all [1, 10, 30, 1] f32 (1200B)
- optimization landed on: low-precision bool planes; works on ~1x1 crop, Pad to 30 (output-free); reduction-based feature extraction

## tick82 — FLOOR ANALYSIS (dry). Two 1200B f32 readers (row_count_all=ReduceL1, col_max=ReduceMax)
are per-color row/col stats, reader-floored. The ~6 (1,10,7,7) bool planes (490B) are the 10-ch 7x7
working set (rect/diamond detection). Tail already bool-pads (out7_b -> Pad -> output). No single lever;
the high slack (2.13) is an illusory peer floor from simpler crop tasks. ~9.4K is genuine.

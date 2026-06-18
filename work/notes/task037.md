# task037 — connect each color's 2 dots with a diagonal (cost 24010, maxHW10)
**RULE VERIFIED 266/266 (numpy). NOT yet built — modest crop EV (~+0.6-0.8, per-channel).**

## Rule
Every color appears as EXACTLY 2 cells, always diagonally aligned (|dr|==|dc|). Draw the
diagonal segment connecting them (endpoints kept). Background unchanged. (Cell-count dist: all
colors have exactly 2 cells.) Main diag if the 2 cells share r-c; anti if they share r+c.

## Construction sketch (per-channel, N=10) — why only ~+0.7
Per-channel (1,10,10,10) planes cost 2000B f16 each (10x the single-channel value-plane tasks),
so even cropped it stays ~12-14K. Plan: cropped one-hot Pk; per-channel bbox (rmin/rmax/cmin/cmax
via task132 iota/reversed-iota trick); mainmask = in_bbox & ((r-c)==(rmin-cmin)); antimask =
in_bbox & ((r+c)==(rmin+cmax)); ismain = (ReduceSum(Pk*mainmask)==2); linemask =
Where(ismain, mainmask, antimask); zero channel0; output = linemask (k>=1) + channel0 where
in-grid & no line. Pad 10->30.

## EV note: this is the per-channel/complex-rule class — crop helps but modestly. Build only if
chasing every point; the simple-rule crop wins were the +1.2-1.7 ones.

## BUILT r87-pending: cost 24010 -> 14407 (+0.51)
Per-channel at N=10, collapsed to a single value plane before Pad (pad costs 1800B not 18000B).
KEY FIX (cost a rebuild): main-vs-anti CANNOT be told from the bbox (a diagonal's bbox is square
either way, so rmin-cmin==rmax-cmax always). Distinguish via sum of r*c over the 2 cells:
main-diagonal cells give rmin*cmin+rmax*cmax, anti give rmin*cmax+rmax*cmin (smaller).
sum_rc = Einsum("nkij,i,j->nk", input, iota30, iota30); ismain = Equal(sum_rc, rmin*cmin+rmax*cmax).
coord = Where(ismain, r-c, r+c); target = Where(ismain, rmin-cmin, rmin+cmax); on-diagonal =
Equal(coord,target). segment = on-diagonal & (rmin<=r<=rmax) [column bound is implied on a slope-1
line] & present. outval = Einsum("nkpq,k->npq", segmf, arange10) (no crossings -> <=1 term/cell).
The +0.51 (vs +1.2-1.7 for the shift-matrix tasks) confirms the per-channel tax: ~5 (1,10,10,10)
planes set a ~14K floor at N=10. Reusable: SUM-OF-rc MAIN/ANTI TEST -> findings.md.

## PASS (claude-derive, 06-14): VALUE-DOMAIN rule VERIFIED 266/266 — but floors ABOVE current. DRY.
Re-derived from data (tmp/probe037.py): the segment-draw == a directional NEAREST-SAME-COLOR fill.
For each bg cell, look both ways along the main diag (UL/DR) and anti diag (UR/DL) for the nearest
nonzero color; fill if the two nearest along a diagonal MATCH (and nonzero). Reproduces all 266.
KEY STRUCTURAL FACTS from the probe (so nobody re-checks):
  - every color appears EXACTLY 2 cells (0 violations); always diagonally aligned.
  - 14 collinear distinct-color pairs EXIST (two colors share a main r-c or anti r+c line) BUT all
    are DISJOINT order [a,a,b,b], never nested [a,b,b,a] -> 0 conflicts. So nearest-color fill is
    valid; "any-dot-both-ways" is NOT (the a-b gap of a collinear pair would mis-fill).
  - main&anti never both fill the same bg cell (0 conflicts) -> mainFill OR antiFill is unambiguous.
  - grid ALWAYS 10x10, same in/out size.
WHY IT DOESN'T BEAT 14407 (the cost verdict — do not re-attempt these two angles):
  - VALUE-DOMAIN nearest-color is an ARGMAX-class reduction (no CumMax op). Sheared to (1,1,19,10),
    nearest-UL needs a masked-ReduceMax over a (19,10,10) tensor + a second (19,10,10) to read the
    value at that position; ×2 directions ×2 orientations ~= 4×3800B ~ 15K > 14407. CumSum/average
    does NOT give nearest (a collinear cell's DR-average mixes the far b-dots). Confirmed dead.
  - PER-CHANNEL cumsum: Pk (1,9,10,10) sheared (1,9,10,19) + fwd/bwd cumsum ×2 orient = 4×3420B ~
    13.7K before the value collapse + pad -> also ~14K. 9 channels is the irreducible cost.
  - Current net (work/best, 14407) is the coordinate/bbox approach (ArgMax+coord planes): coord 2000
    + segmf 2000 + 3 bool per-ch 3000 + padded 1800. Only ~1-1.5K of dtype-golf available (5 f32
    (1,10,10) helpers -> f16) for ~+0.1, not worth reconstructing the builder.
VERDICT: task037 is at/near its floor for this rule. The diagonal-segment-connect rule is in the
per-channel/argmax HARD class (like CC/flood). Skip unless a fundamentally new primitive appears.

## 2026-06-16 u8 output-frame demote (-> 13607, r218) [claude-derive]
Output frame Cast-before-Pad (generic_u8frame.py): value plane `outp1` (integer, range-probed,
<256) -> Cast u8 -> Pad u8 (1800B->900B) -> Equal(u8 palette) -> output. Byte-exact,
function-preserving (hidden-SAFE even if WALL). Value path ['Einsum']-locked
(no u8 kernel) -> FLOORED for further dtype at 13607. The value-path lock does NOT block the
frame; a prior value-path DRY audit (if any) is orthogonal.

## tick60 (2026-06-17, claude-derive) 13607 -> 12398, +0.093 — U8 DIAGONAL-INDEX DEMOTE (offset trick)
Biggest f16 plane was coord (1,10,10,10) f16 = 2000B: a per-cell diagonal-INDEX plane =
Where(ismain, rc=i-j, rpc=i+j). i-j in [-9,9] (NEGATIVE -> can't u8 directly), i+j in [0,18].
LEVER: offset the MAIN-diagonal branch by +9 (rc_u8=i-j+9 in [0,18] fits u8) and apply the SAME +9
to its target rmcm (rmcm_u8=(rmin+9)-cmin, computed as Add-then-Sub to stay non-neg). online=
Equal(coord,target) is byte-UNCHANGED because a constant offset on both sides cancels. coord 2000->
1000; rc went from a computed (1,1,10,10) f16 intermediate (200B mem) to a u8 const init (params).
Anti-diagonal branch (rpc/rpcm) already [0,18], left unshifted. u8 Where/Equal/Add/Sub all work
locally (tick54). 266/266.
REUSABLE: a SIGNED-integer plane (coordinate diffs, distances) that feeds Equal/Where can still be
u8-demoted by OFFSETTING to non-negative, IFF the same offset is applied to whatever it's compared/
matched against (offset cancels in Equal). Compute offset Subs as Add-then-Sub to avoid u8 underflow.
NOT applicable to segmf (other 2000B f16): it feeds Einsum('nkpq,k->npq') which is float-only (MatMul);
the bool AND-chain online/seg/segm (3x1000) is binary-And-forced, can't collapse.

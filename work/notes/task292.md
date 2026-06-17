# task292 — recolor 4->6 at column%3==0 (cost 6305 -> 3677, +0.54) [claude-derive]

Rule (verified 28/28, train+test only — NO arc-gen): 3xW grid (W<=20 observed) of a 4/0 lattice.
A 4-cell becomes 6 iff its ABSOLUTE column index % 3 == 0; everything else unchanged. The recolor
phase is column-absolute (grid is top-left so absolute == grid-relative), independent of the 4/0
lattice's own phase.

## Construction (value space; trivially cheap fixed-column mask)
- V/IG planes cropped to (1,3,W). `colmod3` = FIXED (1,1,W) initializer (1 where col%3==0).
- `mask=(V==4)*colmod3`; `Vout=V+2*mask` (4->6); `Vp1=(Vout+1)*IG`; Cast uint8, Pad->30, Equal [1..10].

cost 3677 (params 848, mem 2832): the Ec crop matrix (W,30) is most of the params; planes are tiny
(3xW). Floor is ~ the 900B pad + the two einsum planes.

## NO-ARC-GEN RISK NOTE
Only 28 examples (no arc-gen) so the hidden W range is uncertain — observed max W=20. Built with a
crop of **W=23** (margin of 3) as a balance: covers likely hidden widths while staying cheap. If the
hidden set has W>23 this task REJECTS in the verify round (reverts harmlessly). The col%3==0 phase is
robust (top-left anchored) so the only risk is the width cap. If it rejects, rebuild at W=29.

## Reusable: for a periodic per-column/row recolor, the phase mask is a FIXED initializer (col%k==p),
no detection needed — `Vout = V + delta*(V==srccolor)*phasemask`. The cheapest class of recolor when
the period and phase are constant across examples. Watch the crop width on no-arc-gen tasks.

<!-- padswap-note -->
## padswap (3059->2849) [claude-derive 2026-06-17]
Tail was Pad(vp[1,1,N,N])->vp30; Equal(vp30,pal)->output. Reordered to Equal(vp,pal)->[1,10,N,N] bool; Pad->output(free), dropping the 30x30 padded value plane. See work/notes/findings.md 'padswap'.

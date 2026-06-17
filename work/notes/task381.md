## F16->U8 DEMOTE (lever L): 3496->3196, +0.0897. Clean GREEN tail (demot<600, missed last tick's >=600 scan). f16 body = small ints (masks/colors), no hard-op coupling -> astype(u8)+Cast to=2, byte-identical (DISABLE_ALL exact). /tmp/u8_demote.py. See findings lever (L).

# task 381 — derive log (2026-06-11, DRY pass — rule derived, build skipped)

## Rule (the obvious one is WRONG)
"Fill 9s where a 0-cell has 2s left AND right in its row" fails 19/265.
TRUE RULE (verified against all mismatches by hand): bridges are PAIRWISE
RECTANGLE connectors. Two 2-rectangles P (left) and Q (right) with row
overlap S bridge across ALL rows of S iff NO third rectangle occupies any
column strictly between them in any row of S. A blocked pair fills NOTHING
(e.g. a width-4 gap fills in one grid, stays empty in another where a
mid-rectangle blocks rows 7-8 of a rows-7-9 overlap — row 9 stays empty
even though locally clear).

Local cell form: cell (r,c) flanked at nearest cols (a,b); let I = maximal
CONTIGUOUS run of rows where BOTH (r',a) and (r',b) are 2; fill iff the
rect I x (a+1..b-1) contains no 2. Verified consistent with all inspected
mismatches (not yet machine-verified over all 265 — do that first if
attempting).

## Why skipped
Current cost 3496, peer floor 2307 -> max +0.42. The dynamic per-cell
flank columns + vertical contiguity machinery costs more than the gap.
Better left to golf_search shaving the existing net, or revisit if the
enum alphabet grows a cheap "nearest-flank one-hot" primitive.

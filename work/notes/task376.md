# task376 — zigzag band tiling (DRY PASS, current 1539)

Rule: H-row zigzag band (single color), output 4H-3 rows = triangle-wave row
indexing src = (H-1) - |(r mod (2H-2)) - (H-1)|, W=17 always.
Already golfed tight: any Equal-palette/V-plane finish costs 1.8K+ (full-
canvas Pad) before reads even start; the ch0-slice read alone is 1.4K.
Current 1539 can't be meaningfully beaten with the standard scaffolds —
floor estimate ~1.2K, gain < 0.2. Skip unless a free-output trick under
500B for dynamic-height row-gathers appears.

## tick80 — LUT-domain-trim (1295 -> 665, +0.6665) ADOPTED

The 1295 net's cost is dominated by TABLE (30,30) int32 = 900 params. TABLE row H is the
triangle-wave row-index array src=(H-1)-|(r mod 2H-2)-(H-1)| for r<4H-3, clamped to row 29
(always-blank) beyond. It's indexed by H1 = #active input rows = band height H.

KEY GEOMETRIC BOUND: output must fit 30 rows, output_rows = 4H-3, so 4H-3<=30 => H<=8 for ANY
valid input. Therefore H1 <= 8 always, and TABLE rows 9..29 are UNREACHABLE for valid inputs.
Trimmed TABLE (30,30)->(9,30) covering exactly H=0..8 — this is PRINCIPLED (the full valid
domain), NOT a data-dependent margin trim, so hidden-safe. Rebuilt rows 0..8 from the formula;
rows 3..6 (the observed range) verified byte-identical to the original. 900->270 params.
39/39 byte-exact. Rest of the net (reader chain + two Gathers) untouched. floor ~665 now.

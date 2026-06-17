# task376 — zigzag band tiling (DRY PASS, current 1539)

Rule: H-row zigzag band (single color), output 4H-3 rows = triangle-wave row
indexing src = (H-1) - |(r mod (2H-2)) - (H-1)|, W=17 always.
Already golfed tight: any Equal-palette/V-plane finish costs 1.8K+ (full-
canvas Pad) before reads even start; the ch0-slice read alone is 1.4K.
Current 1539 can't be meaningfully beaten with the standard scaffolds —
floor estimate ~1.2K, gain < 0.2. Skip unless a free-output trick under
500B for dynamic-height row-gathers appears.

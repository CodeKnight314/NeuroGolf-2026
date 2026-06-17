# task045 — endpoint-match row fill (cost 7425 -> 3462, +0.76) [claude-derive]

Rule (verified 265/265): fixed 10x10. Input has color ONLY at the two row-endpoints (col 0 and
col 9); the interior is always empty. For each row: if the two endpoints are EQUAL and nonzero,
fill the whole row with that color; otherwise leave the row unchanged (the two endpoints stay).

## Construction (N=10, lean — single value plane, arithmetic row-select)
- V crop-Einsum (1,1,10,10) f32 -> Cast f16 Vh. left = Gather(Vh, [0], axis=3), right =
  Gather(Vh, [9], axis=3): two (1,1,10,1) endpoint columns.
- match = And(Equal(left,right), Greater(left,0)) -> per-row bool (1,1,10,1); matchf = Cast f16.
- outV = matchf*left + (1-matchf)*Vh. matchf*left is (1,1,10,1) and broadcasts the matched row's
  color across all 10 columns when added; (1-matchf)*Vh keeps the original (endpoints) on
  unmatched rows. value+1, Pad to 30, Equal(palp1).

cost 3462 (params 332, memory 3130) — the 1800B Pad + Vh/keepV/outV/Vp1 planes; everything else
is a thin (1,1,10,1) column. The old 7425 net ran the same logic on the full 30x30 frame; the win
is purely the crop to true N=10.

## Hidden-set assumptions
Fixed 10x10; input nonzero only at cols 0 and 9 (held 265/265, interior always empty); fill iff
endpoints equal & nonzero. arc-gen covers matched/unmatched mixes and all colors.

## Reusable: ROW-ENDPOINT PREDICATE FILL. Gather the two endpoint columns (1,1,N,1), test a
per-row predicate (Equal & Greater), then SELECT per row by arithmetic: pf*fillcol + (1-pf)*V —
a (1,1,N,1) fill column broadcasts across all columns on the selected rows for free. No Where, no
per-channel planes. Generalizes to any "if a row/col satisfies P, repaint the whole line" task.

## u8 value-chain golf (claude-derive, r144-pending). scratch_u8_einsum_batch.py
Einsum value-plane family: V=Einsum(input) f32 locked -> Cast f16 -> select/arith value chain
(non-neg ints, range-probe verified) -> u8. See scratch for per-task zone split (342: ArgMax
occupancy+coord stay f16, SPLIT one16; 40: ReduceSum count chain stays f32). Pure dtype golf.

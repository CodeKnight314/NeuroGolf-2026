# task329 — keep only the center column (cost 10260 -> 3408, +1.10) [claude-derive]

Rule (verified 266/266): output = input with EVERY cell zeroed except the center column
(index W//2); that column is copied verbatim (including its 0 cells). Grids are odd squares
(3,5,7,9) so the center column is exact = (W-1)/2. Same size as input. (The old 10260 net was a
fat blend-galaxy2025 build — automated lane, never principled-cropped.)

## Construction (value space; detect grid width from the one-hot in-grid mask)
The grid is top-left, bg=0. Out-of-grid cells are all-zero in the one-hot; in-grid cells have
exactly one channel set. So the grid extent IS recoverable:
- `V  = Einsum('nkij,k,pi,qj->npq', input, arange10, E, E)` -> (1,N,N) color-value plane (0 outside).
- `IG = Einsum('nkij,k,pi,qj->npq', input, ones10,  E, E)` -> (1,N,N) = 1 in-grid, 0 out (sum of
  one-hot channels). **This is the general "where is the grid" detector** for top-left placements.
- `colpres = ReduceMax(IG over rows)`; `W = ReduceSum(colpres)`; `cc = (W-1)/2`.
- `colmask[c] = (iota_c == cc)`; `Vkeep = V*colmask`.
- `Vp1 = (Vkeep+1)*IG`  -> in-grid non-center = 1 (bg), center = color+1, out-of-grid = 0.
- Cast uint8, Pad N->30, Equal vs [1..10] -> output (free).

cost 3408 (params 355, memory 3053): two f32 einsum planes (800) -> f16, the 900B uint8 pad, and
a handful of tiny (1,N,N)/(1,1,N) planes. Near the floor for a single-value-plane same-size net.

## Reusable: GRID-EXTENT DETECTION via IG=Einsum(ones-channel) — sum the one-hot channels to get a
1-in-grid/0-out mask, then ReduceMax/ReduceSum to recover H,W when the rule depends on grid SIZE
(center row/col, parity, midpoint). Avoids any reliance on nonzero content (bg=0 is in-grid too).
Combine (Vkeep+1)*IG to re-one-hot a value plane that must keep in-grid bg as ch0 yet leave
out-of-grid all-zero.

## Hidden-set assumptions
Odd square grids (center column well-defined), top-left placement, bg 0 (held 266/266). An even W
would make cc=(W-1)/2 a half-integer -> Equal never matches -> all-bg output (unseen in 266; the
"center column" rule is only defined for odd W anyway).

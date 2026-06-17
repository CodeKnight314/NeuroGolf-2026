# task335 — L-path 8 to 2 (cost 6449, was 17947, +1.02) [claude-derive]

Rule: one 8-cell, one 2-cell; draw 4s in an L: vertical in the 8's column
from (excl) the 8 to the 2's row, then horizontal to (excl) the 2.
Any relative direction. 266/266.

between(x; a,b) = (x-a)(x-b) <= 0 — direction-agnostic interval test, no
Min/Max/branching; exclusive ends = And(Not(Equal)). Locations from the
shared (1,10,30,1)/(1,10,1,30) ArgMax profiles + channel Gathers. Only
three (1,1,30,30) bool planes (two And, one Or); free
Where(path, 4-onehot, input) output. No sentinels — the path never leaves
the grid. 73 params.

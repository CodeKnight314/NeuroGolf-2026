# task055 — 3x3 lattice band colors (cost 4671, was 11534, +0.90) [claude-derive]

Rule: two horizontal + two vertical 8-lines partition the grid 3x3; fixed
scheme: top-mid 2, left-mid 4, center 6, right-mid 3, bottom-mid 1, corners
0, lines 8. 263/263 evaluable (2 examples >30 rows grader-skipped).

v3 (r37): band-spread einsum with LINES AS A 4TH BAND. RB/CB (4,30) f16:
rows 0-2 = And(Equal(CumSum(lineflags), k), Not(line) & occ), row 3 = the
line flags. Colorgrid C (4,4) covers blocks AND lines (line row x line col
cell hits C[3,3] exactly once — bands are disjoint, no double count).
ALL COLORS +1, palette arange(1..10): out-of-grid cells get einsum value 0
which matches NO channel -> no NaN plane, no in-grid mask, no Where at all.
Single (30,30) f16 intermediate: V = einsum("ba,bi,aj->ij", C+1, RB, CB);
Equal(V, pal1) = output. Line detect: r8 == Ws (col-occupancy sum) — works
because non-line rows only carry 8s where vertical lines cross (count 2).

History: v2 11534 (4-Where chain + csent Add ~9K); v1 26225.

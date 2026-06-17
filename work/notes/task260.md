# task260 — diagonal echo with gated 5-triangle offset (cost 12273 -> 4447, +1.02) [claude-derive]

Rule (verified 266/266 over train+test+arc-gen): every grid is fixed **10x10** with exactly the
colors {0, 5, C} (C the unique non-{0,5} color). C forms ONE diagonal at offset d0 = c-r. The 5s
form triangle(s) flush against the diagonal. Output: remove the 5s, keep the C diagonal, and add
an "echo" diagonal of C two steps past the furthest 5 on each side that HAS 5s:
- let max5 = max(c-r over all 5-cells), min5 = min(c-r over all 5-cells).
- if max5 > d0: echo diagonal at offset **max5 + 2**.
- if min5 < d0: echo diagonal at offset **min5 - 2**.
The +2/-2 gate is essential: e.g. d0=5, 5s all on the minus side with max5=4 -> 4>5 is false, so
NO plus echo (a naive max5+2=6 would be wrong). Off-grid echoes (|offset|>9) vanish for free.

## Construction (N=10, all grids in-grid so no ingrid mask)
- C scalar: present[k] = ReduceMax(input, axes=[2,3]); C = sum_k present[k]*wC[k], wC = arange with
  indices 0 and 5 zeroed (so only the C channel contributes). Mul + ReduceSum(axes input).
- V-plane crop Vp1=Einsum("nkij,ck,pi,qj->ncpq", input, arange(0,10), E, E) (1,1,10,10) f32.
  Cmask=Equal(V,C); Five=Equal(V,5).
- **offset extraction via the constant diff[i,j]=j-i matrix (f16, 100 params)**: a masked reduce
  reads the offset of a set of cells directly — d0 = ReduceMax(Where(Cmask, diff, -99));
  max5 = ReduceMax(Where(Five, diff, -99)); min5 = ReduceMin(Where(Five, diff, 99)). Sentinel -99
  / +99 are below/above any real offset so absent cells never win. No division, no ArgMax.
- gated echoes: echoP = Where(Greater(max5,d0), max5+2, 99); echoM = Where(Less(min5,d0), min5-2,
  -99). The losing sentinel (99/-99) is out of diff's [-9,9] range -> its Equal never fires.
- draw: mask = Or(Equal(diff,d0), Equal(diff,echoP), Equal(diff,echoM)). All three diagonals at
  once; off-grid offsets match nothing.
- collapse: Vp1 = 1 + C*mask (Where(mask, C16, 0) + 1); Pad to 30 (f16, 1800B); Equal(palp1=
  arange(1,11)) -> output. Background->1->ch0, diagonal->C+1->chC, pad->0->all-zero.

cost 4447 (params 445, memory 4002); the 1800B Pad dominates, the rest is ~a dozen (1,1,10,10)
planes (f16/bool). gain +1.02 — a clean geometric rule on a small fixed grid is a big crop win.

## Hidden-set assumptions
Fixed 10x10 (held 266/266, n_inshapes=1); exactly colors {0,5,C}; C on a single full diagonal;
echo always exactly +/-2 past the furthest 5 (held 266/266); echoes that fall off-grid are absent.
arc-gen covers d0 sign/magnitude, one- and two-sided triangles, and varying C.

## Reusable: DIFF-MATRIX OFFSET EXTRACTION + GATED DIAGONAL DRAW (findings.md). The same constant
diff[i,j]=j-i used for the shift-translate primitive also reads/writes diagonals: masked
ReduceMax/Min(Where(mask, diff, sentinel)) extracts a cell-set's c-r offset; Equal(diff, k) draws
the diagonal at offset k (off-grid k vanishes). Any "draw diagonal lines at data-computed offsets"
task is now cheap.

## r146 (claude-derive) u8 2-zone golf 4447 -> 3346 (+0.28), 266/266 exact, gated+adopted
echo-mark net. COORDINATE zone (dC/d0/dplus/max5/dminus/min5/gateP/echoP/gateM/echoM + diff/neg99/
pos99/two16) uses +-99 sentinels + ReduceMin + negatives -> KEEP f16. Bridges to value plane are
BOOL (m1/m2/m3=Equal, mask=Or -> dtype-free). VALUE plane Cval16=Cast(Cval f32->u8 DIRECT, dominant
colour 0-9)/mc=Where(mask,Cval16,zero16)/Vp1/padded -> u8 (zero16/one16/palp1->u8). padded 1800->900.
Same 2-zone template as task84/225 (signed-coord f16 + value-u8, bool bridge).

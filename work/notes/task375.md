# task375 — X through the hole (cost 2040, was 4419, +0.77) [claude-derive]

Rule: solid grid, one 0 hole; both diagonals through the hole -> 0. 58/58.

v2: 11 nodes. Hole coords via two iota Einsums on ch0
("bchw,c,h->b" / "bchw,c,w->b"). X mask = Equal(ar, ac) where
ar = Where(row-occ, |r-hr|, NaN) f16 (1,1,30,1) — Equal(NaN,x)=false
replaces in-grid And-planes. output = Where(xm, onehot0-const, input),
free. Only 2-D tensor is the 900B bool mask.

## v3 (r37): 2040 -> 1684 (+0.19)
Side vectors moved to f16 (const f16 iotas; Sub/Abs/Where at 60B each);
occupancy via ReduceMax axes-ATTRIBUTE keepdims=1 -> (1,1,30,1)/(1,1,1,30)
directly, no Reshape, no axes inits. GOTCHA: ORT einsum "bchw->hb"
(transposed output) fails at RUNTIME with a CopyCpuTensor size mismatch —
use ReduceMax/ReduceSum keepdims for column-vector profiles.

## tick82 — FLOOR ANALYSIS (dry). cost 1684 dominated by t21 (1,1,30,30) bool 900B diagonal mask =
Equal(rowdist, coldist) broadcast; must be full 30x30 to drive the final Where(t21, input, color0) ->
output. f16 working planes (t15-t20, 60B) use a load-bearing NaN sentinel (Where ...->nan) so inactive
rows/cols never match in Equal -> can't u8-demote without distinct sentinels + added cast planes (net <+0.05).

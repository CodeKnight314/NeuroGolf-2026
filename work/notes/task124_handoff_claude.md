# task124 — analysis handoff (current 8103, realistic floor ~6.4K, +0.23)

Detection is nearly FREE: M = Conv(input, input) — pass "input" as BOTH data
and weights (shapes line up: (1,10,30,30) as (M=1,C=10,30,30)), pads
[7,2,0,2] -> (1,1,8,5) f32 160B = match counts for p in 0..7, s in -2..+2.
Valid (p,s) iff M == (H-p)*(10-|s|) (zeros outside grid contribute 0).
Exclude p=0 and p>=H (E=0=M false positive) via const masks; pick first in
priority (p asc, s in [0,1,2,-1,-2]) with a priority-weight const + ArgMax;
p = 7 - idx//5, s = idx%5 - 2 arithmetically.

Apply floor is the problem: value plane needs Slice(1,9,8,10) 2880 + Conv
320 + cast (~3.4K), apply via row-Gather + GatherElements col shift (~1.3K,
int32 indices), Equal palette at 10x10 (1000B bool) + **bool-Pad as free
output** . Total ~6.4K vs 8103 = +0.23 only. GridSample-on-input alternative
(out (1,10,10,10) f32 4000B + free Pad output) is no better.
Build only when the queue is dry.

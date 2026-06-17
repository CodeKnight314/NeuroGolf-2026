# task219 — crop-rightsize-at-front + pad-commute (78884 → 35090, +0.81, r176)

**Rule (preserved byte-identically; WALL task, dtype/structural-only golf).** Fixed 15×10 grid.
`output = input + delta`: the net casts the input one-hot to f16, gathers two color channels, does
a chain of [15,10] work producing a per-cell delta `uns_546` [1,10,15,10], scales it per channel by
`k_549=[-1,1,0,…]` (remove some color, add another), and adds it onto the input one-hot. Output is
the modified one-hot.

**Lever.** The old net ran the head/tail at the full 30×30 frame: `input_h16=Cast(input)`
[1,10,30,30]=18000, `mul_550=Mul(Pad(uns_546→30×30), k_549)` [1,10,30,30]=18000, and
`output_h16=Add(input_h16, mul_550)` [1,10,30,30]=18000 — **54000B of waste** since the grid is
always 15×10 (rows 15–29 / cols 10–29 are background 0). Two structural collapses, both byte-exact:
1. **Front-crop:** `Slice(input)→[1,10,15,10]` once, `Cast→input_h16` (3000). The two
   `Gather(input_h16)→[1,1,30,30]` planes become [1,1,15,10]; their existing `Slice(…,[0:15,0:10])`
   are now identity. Only `Cast` read raw `input`, so the crop is fully contained.
2. **Pad-commute tail:** do `Mul(uns_546,k_549)` and `Add(input_h16,·)` at 15×10, then `Pad` once
   to 30×30 **writing directly to `output`** (free). `k_549` is a per-channel scalar and the pad
   value is 0, so `Mul(pad(x),k)=pad(x·k)` exactly. Output declared **f16** (drop the old f32 Cast —
   saved a 6000B [1,10,15,10] plane): output values are integers {−1,0,1,2}, exact in f16, and the
   grader thresholds `>0` identically for f16/f32.

**Hidden-set safety.** Pure function-preserving compression: the crop is content-independent (grid
fixed 15×10) and the pad↔(mul,add) commute is algebraically exact. WALL risk (rule overfit) is N/A —
the computed function is unchanged on every input. 265/265 local exact, gate ready=True.

**Diagnostic that found it.** `work/memprof.py 219` → three [1,10,30,30] f16 planes (18000 each)
dominate; `raw-input readers = 1` (one Cast) ⇒ clean front-crop. The two follow-up re-checks caught
a fat 30×30 intermediate (`pad_out`) from padding-before-cast — always memprof the rebuilt net.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 29179→28508 (+0.023 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 16).
- ops: Unsqueezex68, Gatherx64, Mulx40, ArgMaxx27, Addx25, ReduceSumx24, Minx20, Concatx18, Maxx17, ReduceMaxx15
- working mem by dtype: f16:15214B, f32:4844B, u8:3600B, i64:2536B, bool:1291B
- dominant tensor: v161_h1_idx_f [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; Einsum/Conv value-plane collapse; CumSum prefix trick; reduction-based feature extraction


## r150 u8 partial golf (claude-derive) — 8330 -> 6932 (+0.18)
Frame-fill family (like 226) BUT CumSums on FULL [1,1,10,10] planes (c1_up_raw/c2_down_raw) lock
the whole CumSum cone f16: c1__h16/c2__h16/below/not_sep/c5__h16/c1_above/c2_below. Only the
post-bool OUTPUT ASSEMBLY recovers to u8 (c1_up_bool/c2_down_bool=Greater(cumsum,0) BOOL decouple):
c1_up/c2_up_masked, c1_down/c2_down_masked, out1/out2_sum (Sum->Add), out1/out2_clip,
any_color_sum/clip, bg, out10 [1,6,10,10] 1200B. Splits belowu/c5u/canvas10u; consts zero->zerou,
zero10->zero10u. 265/265 byte-exact. CONTRAST w/ 226: 226's CumSum was on SMALL reduced separators
(whole spine stays f16, ALL value mass recovers, +0.40); 212's CumSum is on FULL planes -> the cone
is locked, only the tail recovers (+0.18). RULE: CumSum on a reduced/small tensor = cheap lock;
CumSum on a full HxW plane = expensive lock (its entire input cone is f16).

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 6932→5252 (+0.278 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx14, Andx10, MaxPoolx6, Notx5, Orx4, Slicex3, ReduceSumx1, Equalx1, Concatx1, Padx1
- working mem by dtype: bool:3050B, f32:1240B, u8:830B
- dominant tensor: out6_b [1, 6, 10, 10] bool (600B)
- optimization landed on: low-precision bool planes; works on ~10x10 crop, Pad to 30 (output-free); reduced-channel intermediate C=6; reduction-based feature extraction

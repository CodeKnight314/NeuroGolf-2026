# task392 — FIXED 10x10 template-match + per-color masking (crop/output-collapse win)

RULE (existing net's function, preserved): Slice(input)->10x10; a MatMul-to-templates (v0) + L2 +
ArgMax picks a packed index -> coordinate arithmetic (Div/Floor/Mod) -> v54 [1,1,10,10] result;
per-color presence (ReduceMax) masks v54 into the 10 output channels.

## r175 WIN — TWO STRUCTURAL COLLAPSES: 30794 -> 7630 (+1.395, claude-derive). 266/266 exact. WALL (function-preserving ⇒ wall-risk N/A).
(1) v60 = ReduceMax(v36__h16) where v36=Slice(input)->[1,10,10,10] f32 (4000)+cast f16 (2000) was only
    per-channel color PRESENCE. ReduceMax over the FULL one-hot `input` (axes 2,3) is identical
    (out-of-grid=0) ⇒ read `input` directly, DROP v36+v36__h16 (-6000).
(2) Output was 11 [1,1,30,30] planes (1800 ea): v56=Pad(v54 to 30x30 via zero-Concats v8/v9),
    v59=Pad(v57), v69..v76=Mul(v56, scalar_presence). Pad value 0 + scalar mask ⇒ Mul(pad(v54),m)==
    pad(v54*m). So mask at 10x10 (ch_i=Mul(v54,m_i)) and Pad the [1,10,10,10] ONCE to [1,10,30,30]
    -> output. v7 (channel 0) is ALL-ZERO ⇒ ch0 = zeros[1,1,10,10]. Drops the 11 big planes (~20000).
Also pruned now-unused zero consts v7/v8/v9 (-1700 params). opset 10 (Pad/ReduceMax attrs).

GENERAL (output-collapse): when a net pads a small result to 30x30 EARLY and then does only
broadcast-scalar Muls / per-channel assembly before output, the Pad commutes to the END — do all
masking/assembly at grid size and Pad the assembled [1,10,h,w] ONCE to output (free). Pairs with
ReduceMax/ReduceSum-over-input collapse (a full-frame reduce == grid reduce since out-of-grid is 0).

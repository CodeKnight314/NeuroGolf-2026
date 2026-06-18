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

## tick51 pass — VALUE-PLANE COLLAPSE of the one-hot Concat tail (7502 -> 5492, +0.31, claude-derive)
The output one-hot `out10` [1,10,10,10] f16 (2000) was Concat of 10 channel planes:
  ch0 = v7_10 (ALL-ZERO const, never active — 100 wasted params),
  ch5 = v57 = (1 - v54)  -> background color 5,
  ch{1,2,3,4,6,7,8,9} = v54 * flag_c   (8 Mul planes @ 200 = 1600; single fg color).
Probe-verified: v54 ∈ {0,1} always, v57==1-v54 always, ch0 never active.
COLLAPSE to a uint8 value plane (drops out10 2000 + 8 Mul planes 1600 + v7_10 100 = 3700,
adds ~1700): fgc = ReduceSum(Concat(v61..v68) * [1,2,3,4,6,7,8,9]) = the single fg color;
  v_val = 5*v57 + v54*fgc  -> Cast u8 [1,1,10,10]
  v_val_pad = Pad(v_val, sentinel=255) [1,1,30,30] u8 (900)   (255 => off-grid one-hot all-zero)
  output = Equal(v_val_pad, palette[0..9] u8)  -> BOOL [1,10,30,30] (free)
Required opset 10 -> 14 (uint8 Pad + uint8 Equal; opset-10 Pad is float-only AND Equal is
int-only -> can't compose a value plane). Used onnx.version_converter to bump (auto-fixes the
existing ReduceSum/Unsqueeze axes->input), then replaced the tail. 266/266 byte-exact.
HIDDEN-SAFE on WALL: byte-identical function to the prior verified net (same fg-single-color
assumption the original already relied on). Output type set BOOL.

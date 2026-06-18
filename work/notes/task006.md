# task006 — 2-color And-mask (395 -> 269, +0.37, claude-derive)
Output binary: fg = And(a,b) of two input channel slices -> color 2; else color 0. Original
mapped (bg,fg) -> 10ch one-hot via Conv W[10,2,1,1] (W[:,0]=color0, W[:,1]=color2), small_out
[1,10,3,3] f16 (180) -> Pad. tick51 value-plane: v_val = 2*fg_float -> Cast u8 -> Equal(palette)
-> BOOL onehot [1,10,3,3] (90) -> Pad. opset 10->14 (version_converter). 266/266.

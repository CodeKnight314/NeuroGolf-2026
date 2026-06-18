# task186 — red-template LUT (351 -> 335, +0.03 marginal, claude-derive)
Binary output (color 0 / color 2): red_4d {0,1} pattern Gathered from red_bank by blue-count idx.
Original Concat one-hot small_out [1,10,3,3] f16 (180). tick51 value-plane v_val=2*red_4d ->
Equal(palette) -> bool onehot (90) -> Pad. opset 10->14. 267/267. Small net, marginal gain.

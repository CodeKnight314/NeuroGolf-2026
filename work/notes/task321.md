# task321 — bool-tail collapse (883 -> 563, +0.45, claude-derive)
region_b is ALREADY a bool one-hot [1,10,4,4] (160), Cast->f16 (320) ONLY to feed Pad
(opset-13 Pad is float-only). tick51 fix: bump opset 13->14 (ORT Pad-14 accepts bool), drop
the Cast, Pad region_b bool directly -> BOOL output. Drops the 320 f16 plane. 267/267.
= tick27 bool-tail collapse unblocked by an opset bump.

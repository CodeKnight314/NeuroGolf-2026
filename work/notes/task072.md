# task072 — binary occupancy-diff (1309 -> 1029, +0.24, claude-derive, was canon)

Output is 2-color (color 0 / color 3): combined = Abs(L_occ - R_occ) in {0,1}; color 3 where
combined=1 else color 0. Original built chan_stack [1,10,6,5] f16 (600) by Concat (ch0=1-combined,
ch3=combined, rest zero) then Pad.

## tick51 VALUE-PLANE COLLAPSE (Equal-then-Pad): v_val = 3*combined -> Cast u8 [1,1,6,5] ->
Equal(palette[0..9] u8) -> BOOL onehot [1,10,6,5] (300) -> Pad -> output. 300 < f16-600.
Needed opset 10->14 (uint8 Equal) via onnx.version_converter. 268/268. Output type BOOL.

## tick81 — algebraic fold x3 (1029 -> 817, +0.2307) ADOPTED
Old 12-node chain: Slice L/R -> Cast f16 -> Sub 1 (L_occ/R_occ) -> Sub (lmr) -> Abs -> Mul3
-> Cast u8 -> Equal(palette 0..9) -> Pad. Three folds, all byte-exact algebraic identities:
 (1) the two -1 background offsets CANCEL in the subtraction: (L-1)-(R-1) == L-R -> drop L_occ,R_occ,hc_one.
 (2) fold the *3 color-remap INTO the Equal palette: combined in {0,1}; palette [0,255,255,1,255...]
     lights ch0 when combined==0 and ch3 when combined==1 directly -> drop Mul, three72.
 (3) Equal runs in f32 -> drop u8 cast and the two reader f16 casts; work entirely f32.
Collapses to Slice,Slice,Sub,Abs,Equal,Pad (6 nodes). 268/268. Tail already bool-pad (6x5 onehot 300B,
K^2=30<<90 crossover). Readers (1,1,6,5) f32 120B x2 are the floor now; onehot 300B; cost 817.

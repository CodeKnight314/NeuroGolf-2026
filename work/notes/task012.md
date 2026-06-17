# task012 — unit-plus motif stamp/expand (cost 12631 -> 7391, +0.54) [claude-derive]

Rule (verified 265/265): fixed 12x12. Input = sparse unit-plus motifs, each a center cell color A
with 4 orthogonal arms color B. Output replaces each motif with a fixed 5x5 stamp centered at the
center cell — color A on BOTH diagonals (9 cells), color B on the + cross arms (8 cells):
  A . B . A
  . A B A .
  B B A B B
  . A B A .
  A . B . A
A = the rarer / center color, B = the arms. Background stays 0. A and B keep the puzzle's two
colors (vary per grid).

## Construction (N=12)
- V-plane crop; nz = Greater(V,0.5). centers = nz AND (Conv(nz, plus-kernel)==4): in the sparse
  input only the center has 4 nonzero neighbors (arms have 1). Geometric, robust (matches the
  min-count identification 265/265, no count-tie risk).
- **stamp via Conv** (NOT ConvTranspose): both stamp kernels are centrally symmetric, so ONNX Conv
  (cross-correlation) equals the convolution that drops the kernel at each center. Astamp =
  Conv(centers, kA, pad=2), Bstamp = Conv(centers, kB, pad=2). Threshold Greater(.,0.5) -> masks
  (A/B stamps never collide, verified 0/265, so no precedence needed).
- A_val = ReduceMax(V * centers) (centers are all color A). B_val = colorsum - A_val where colorsum
  = sum_k k*present[k] (present = ReduceMax(input over spatial)) = A+B (only two nonzero colors).
  Avoids a second masked value plane.
- additive value+1 collapse: outV = A_val*AstampMask + B_val*BstampMask; Vp1 = outV+1; Pad to 30;
  Equal(palp1) -> output.

cost 7391 (memory 6930, params 461); the 1800B Pad + ~16 (1,1,12,12) f16/bool planes. The N=12
frame (144-elt planes at 288B) keeps it above the N=10 tasks but it's still a clean +0.54 crop.

## Hidden-set assumptions
Fixed 12x12 (n_inshapes=1, held 265/265); exactly 2 nonzero colors; motifs are unit-pluses with all
4 arms in-grid (so center has 4 nonzero neighbors — held 265/265); 5x5 stamp constant; stamps don't
collide A-on-B. arc-gen covers multiple motifs and both color orderings.

## Reusable: SYMMETRIC-KERNEL Conv == stamp. To drop a fixed (centrally symmetric) pattern at each
detected point, skip ConvTranspose and just Conv(points, kernel) — cross-correlation = convolution
for symmetric kernels. Detect "interior/center" points cheaply with Conv(nz, neighbor-kernel)==k.

## u8 value-tail (r147): 7391 -> 5629 (+0.273, claude-derive)
Conv-cored (3 Convs, NO u8 kernel) so V/nzf/ncount/Acf/Astamp/Bstamp stay f16; present/csum
input-coupling+ReduceSum stay f32. U8 the post-Conv VALUE TAIL: stamp masks AsF/BsF (flip Cast->u8)
+ output assembly pa/pb/outV/Vp1/padded. Colours Aval/Bval bridge the f16 csum chain so they stay
f16 — INSERT AvalU/BvalU=Cast(->u8) at the pa/pb Mul boundary (vals 1..9 exact). one16/palp1->u8.
padded 1800->900 + 5 planes 288->144. 265/265 byte-exact. builder scratch_task012_u8.py.

# task368 — stamp template over 5-blocks (cost 8920, was 30032, +1.21) [claude-derive]

Rule: 10x10 with one multicolor template (bbox 3x3/3x4/4x3) and 1-2 solid
5-blocks of the same size; output = blocks replaced by the template. 265/265.

- anchors = Relu(Conv(m5, TL-corner kernel)) exact 0/1, no Equal.
- template kernel = dynamic 4x4 Slice of the (1-m5)*value plane — PAD the
  plane by 4 first: a dynamic Slice whose end exceeds the dim CLAMPS and
  changes the output SHAPE (broadcast crash downstream); masked to true
  extent with Less(iota, h/w) vectors.
- stamps = ConvTranspose(anchors, kernel) places UNFLIPPED at each anchor;
  V = template-values + stamps; Pad(value=100); free Equal.
- value plane Conv(input, chiota) (3600B) is the only big tensor. 74 params.

## v2 (r38): 8920 -> 5621 (+0.46)
Mechanical modernization: Conv(chiota)@30 (3600B) + Slice 10x10 (400B)
-> dummy-operand einsum "ih,bchw,jw,c,x->bxij" at (1,1,10,10) (E10 eye
300 params, net -3299). Stamp machinery untouched.

## r145 (claude-derive) u8 AUDIT -> DRY (scanner false-positive, ConvTranspose-locked)
big plane t61=Pad(t60), t60=Add(t24,t59), t59=Slice(t58), t58=ConvTranspose(t26,t57) -> ConvT-LOCKED
f16 (no u8 kernel) cascades to t60/t61. Plus Conv/Relu/Min/ArgMax(x4) spine. The value plane t24 is
entangled (feeds ReduceMax->Min->ArgMax AND the ConvT-add). FLOORED for u8.

## 2026-06-16 u8 output-frame demote (-> 4821, r218) [claude-derive]
Output frame Cast-before-Pad (generic_u8frame.py): value plane `t60` (integer, range-probed,
<256) -> Cast u8 -> Pad u8 (1800B->900B) -> Equal(u8 palette) -> output. Byte-exact,
function-preserving (hidden-SAFE even if WALL). Value path ['Conv', 'ConvTranspose', 'Einsum', 'Min']-locked
(no u8 kernel) -> FLOORED for further dtype at 4821. The value-path lock does NOT block the
frame; a prior value-path DRY audit (if any) is orthogonal.

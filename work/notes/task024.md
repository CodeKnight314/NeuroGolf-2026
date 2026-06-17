# task024 — separable R x C mask recolor (SOLVED, 266/266)

cost 5973 -> 4354 (claude-derive, 2026-06-16, scratch_task024_u8.py), +0.316.
Function-preserving u8-demote of a pure 0/1 set-algebra net (byte-exact 266/266, gate-verified).

## Net shape (what it computes)
output = Mul(R, C), R [1,10,30,1] x C [1,10,1,30] broadcast -> [1,10,30,30] (the FREE output).
All planes derive from 4 ReduceMax(one-hot input) occupancy maps (per (channel,row),
(channel,col), (row), (col)) -> {0,1}. Slice picks blue/green row-presence and red col-presence;
Add/Sub/Mul do set algebra; Concat assembles the 10-channel R and C. Separable per-channel.

## u8-demote (the win): 5973 -> 4354
- The 4 ReduceMax outputs read the FREE f32 input -> ReduceMax(f32)=f32, f32-LOCKED (casting
  the input would add a 9000B (1,10,30,30) plane). They stay f32 (2640B). Their existing
  Cast->f16 nodes flip to Cast->u8 (all_row_h16/all_col_h16/row_occ_h16/col_occ_h16, 600->300
  / 60->30). Every downstream f16 set-algebra plane (R,C,masks,...) retyped u8.
- OPSET BUMP 10->14 REQUIRED: opset<=10 Mul/Add/Sub do NOT accept uint8 (added opset 14).
  Slice-as-inputs + ReduceMax-axes-attribute signatures unchanged across 10->14; grader accepts
  opset 14. Also set the graph OUTPUT decl to u8 (Mul(u8,u8)=u8; output is free; >0.0 thresholds
  u8 0/1 identically).

## The signedness trap + the truly-safe fix (KEY)
not_bg = Sub(one, bg_plus_g), bg_plus_g = Add(blue_row, green_row). A row with BOTH a blue and
a green cell gives bg_plus_g=2 -> not_bg=-1. In f16 the -1 makes output<=0 (NOT lit); naive u8
Sub would WRAP 1-2 to 255 (LIT) -> a DIFFERENT function on a hidden both-colors row.
range_probe shows bg<=1 in ALL local data, but for byte-identity on ALL inputs we REWROTE
  not_bg = Equal(bg_plus_g, 0) (= "neither blue nor green") + Cast(bool->u8).
Identical to f16 at bg in {0,1}; at bg=2 gives 0 -> not lit, matching f16's -1 -> not lit. So
truly function-preserving (not a data-refit). not_red = Sub(one_u8, red_col) is kept as-is
(red_col<=1, no underflow).

## Hidden-set assumptions
None beyond the banked net's. The dtype demote + Equal-rewrite are byte-identical to the f16
net on EVERY input (verified by construction at the only divergence point, bg=2). Hidden-safe.

## Verdict / reusable lesson
LESSON: a pure ReduceMax-occupancy + set-algebra net (no Einsum/Conv/ReduceSum in the value
path) is fully u8-demotable; watch for Sub-underflow (1 - OR-as-sum) and replace with
Equal(.,0) to stay byte-identical. opset<=10 nets need an opset->14 bump for u8 arithmetic.
Residual 4354 = the 2640B f32 ReduceMax planes (free-input-locked) + the u8 chain.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 4354→4317 (+0.009 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Slicex5, ReduceMaxx4, Castx4, Andx3, Notx2, Concatx2, Orx1, Padx1
- working mem by dtype: f32:3000B, bool:1290B
- dominant tensor: rmax30f [1, 10, 30, 1] f32 (1200B)
- optimization landed on: works on ~15x15 crop, Pad to 30 (output-free); reduction-based feature extraction

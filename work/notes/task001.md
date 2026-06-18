# task001 — 3x3 -> 9x9 self-tiling fractal (2690 -> 1993, +0.30, claude-derive)

RULE (numpy 268/268, always single fg color): out[3a+r, 3b+c] = in[r,c] if in[a,b]!=0 else 0.
Equivalently out is BACKGROUND(0) at (R,C) iff bg[R%3,C%3] OR bg[R//3,C//3], where bg=(cell==0).

## BUILD (1993; opset 14, ir 7)
Mask (unchanged from team-merge net): bg3b = (input[:, :, :3, :3] ch0) > .5  [1,1,3,3] bool.
  pat_bg9 = Tile(bg3b,[1,1,3,3])  -> bg[r,c] term (inner pattern).
  sel_bg9 = Gather(Gather(bg3b, blk_idx=[0,0,0,1,1,1,2,2,2], ax2), blk_idx, ax3) -> bg[i,j] term.
  out_bg_mask = Or(pat_bg9, sel_bg9)  [1,1,9,9] bool.
fg color: color_fg = ReduceMax(p3_fg u8->f16) [1,9,1,1] (one-hot over colors 1..9);
  fg_u8 = Cast(ReduceSum(color_fg * [1..9], ax1)) -> scalar fg color index.

## TAIL REBUILD (the win): replaced f16 out9 [1,10,9,9]=1620 with a uint8 VALUE PLANE.
  v9 = Where(out_bg_mask, zero_u8, fg_u8)  [1,1,9,9] u8 (81)   (bg cell -> 0, else fg color)
  onehot9 = Equal(v9, palette[0..9] [1,10,1,1] u8)  -> BOOL [1,10,9,9] (810)
  output = Pad(onehot9, [..,21,21], False)  [free, writes 'output' bool]
Old tail one-hot was f16 10ch @ 9x9 = 1620; new = v9(81)+onehot9-bool(810) = 891. Saved ~730.

## KEY: required opset 9 -> 14 (uint8 Equal needs opset 11+). Converted the 3 attribute-Slices
and the Pad to opset-14 INPUT form. uint8 Where (DATA branches) + uint8 Equal both run in local
ORT 1.23.2. Graph output type set to BOOL (grader thresholds > 0.0, bool is fine).
Hidden-safe: byte-identical function to the prior net (NOT in WALL list).

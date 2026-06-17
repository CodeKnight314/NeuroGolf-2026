# task273 — color-4 interior fill (cost 5937 -> 4337, +0.314 r-pending claude-derive). 266/266.

FIXED 10x10. Rule: a color-4 cell's empty neighbours get filled with color 2 if the cell is
"interior" = has >=1 color-4 cell in ALL FOUR diagonal quadrants (tl/tr/bl/br), computed via
exclusive CumSum in H (above/below) then W (the 4 quadrant counts). out = 4 where color-4,
2 where interior-fill, else 0; re-onehot via Equal(color_out, class_values) -> Pad 30.

## THE WIN: full f32->f16 chain demotion, UNLOCKED BY OPSET 13->14 (f16 CumSum), same lever as
[[task356]]. ALL f32 is CumSum counts (0..10, f16-exact) or value planes {0,2,4} compared to the
{0..9} palette by Equal (f16-exact). Demote the 6 CumSum count planes + out4/out2/color_out (9
planes 400->200) + the 5 f32 constants (two/four/half/zero/class_values) to f16, + insert ONE
ch4_h=Cast(ch4->f16) feeding the 4 ch4 consumers (CumSum x2, Mul, LessOrEqual). ch4=Slice(input)
stays f32 (input-reader floor). 4000 f32 -> 2400 mem. Bump default-domain opset 13->14 (f16 CumSum
rejected at 13 in this ORT, works at 14; all other ops stable; grader accepts opset 14).
builder: scratch_task273_f16.py. Function byte-identical -> hidden-safe.

# task061 — diagonal-ramp periodic pattern (17928 -> 2961, +1.80, claude-derive)

18x18 fixed crop (267/267). class clear_colors. NOT in canon (original-baseline net, never
re-tracked) but part of the verified 400/400, so the baseline computation is hidden-correct;
this golf is a byte-exact replica of it (same Mod/Equal, only dtype + output path changed).

## CORRECTION to the prior triage (which said "square-periodic INPAINTING, needs per-cell
voting, SKIP"): that was WRONG. The pattern is a DIAGONAL RAMP — colour = ((r+c) mod P) + 1,
where rc is a fixed (r+c)-style 18x18 ramp and P = #distinct colours. No voting/symmetry-fold
needed: every residue class is deterministic, so one Mod restores the whole grid. The baseline
net already exploits this; my job was only to make it cheaper.

## RULE (verified 267/267, computation unchanged)
presence = ReduceMax(input) per channel -> pres_idx = presence*[0..9] -> P = ReduceMax = max
present colour index. valmod = Mod(rc, P) = cycle position. Colour channel k lit where
valmod == k-1 (km1 = [-1,0..8]; channel 0 / colour 0 is NEVER lit).

## BUILD (2961; opset 14) — drop the f32 cast + u8 value-plane collapse
The f32 best (opset 10) ended: eq=Equal(valmod,km1) bool [1,10,18,18]; eqf=Cast(eq,f32)
[1,10,18,18] = **12960B**; Pad(eqf)->output. The Cast existed ONLY because opset-10 Pad has
no bool kernel. Two collapses:
1. opset-14 Pad takes bool -> drop eqf entirely (~4968, +1.28 alone).
2. Single u8 VALUE plane: Cast valmod->u8 [1,1,18,18] 324; Pad with SENTINEL 200 -> vpad u8
   [1,1,30,30] 900; output = Equal(vpad_u8, km1_u8). The whole 10-channel one-hot (eq 3240
   + eqf 12960) collapses to one u8 plane + free Equal->output.
   - km1_u8 = [255,0,1..8] (the -1 bg sentinel -> 255; valmod in [0,9] never hits 255, so
     channel 0 stays always-off, byte-identical).
   - SENTINEL 200 not in {255, 0..8} -> out-of-grid pads to all-false. Mod stays i32 (cast to
     u8 AFTER); ORT has u8 Cast/Pad/Equal. rc copied byte-exact from the original net.

## GENERIC LEVER (findings.md): TRAILING `Cast(bool->f32) -> Pad` IS PURE WASTE on any
opset<=10 net — that cast only existed because old Pad lacked a bool kernel. At opset 14, Pad
bool directly (drop the f32 [1,10,H,W] plane). STRONGER form when the one-hot is a
periodic/positional Equal: keep the single VALUE plane (u8), Pad with a non-palette SENTINEL,
Equal AFTER the pad -> output (the 10-channel expansion never materialises). Sentinel must
dodge every palette entry incl. the -1/255 bg slot. Cousin of task196/202 sentinel rules.

## HIDDEN-SET: diagonal-ramp periodic fill, period = #distinct colours; byte-identical to the
verified baseline net (only dtype/output path changed). Safe.

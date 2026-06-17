# task187 — border flood enclosure (cost 44846, AUDITED r59: low ROI, skip)

Rule: line maze on bg; outside (border-connected open cells) -> 3,
enclosed pockets -> 2, lines keep color. TRUE flood (blocked-4-ways
alone = 32/266).

Banked is SMART already: blocked-4-ways cells (not wall-surrounded
in row+col) = guaranteed-outside SEEDS, then only 6 cross-Conv+Mul
flood steps refine (probe: max 5 needed over 266). 26-frame, V0 +
NaN-fill output trick. Fat is structural: flood 6x2704B = 16.2K +
blocked4 bools ~6K + V/assembly. Re-golf floor ~35K = +0.25 — not
worth the build. SKIP unless a fundamentally cheaper enclosure trick
appears (segment-max sweep floods all cost more in ONNX).

## UPDATE 2026-06-14 (claude-derive): rule RE-VERIFIED 266/266 (border-flood; bg+1 wall W,
W never in {2,3}; outside=3, enclosed=2, walls=W; grids 20-25, max dim 25). The CONCRETE
dtype lever the r59 audit gestured at: the 6 flood planes are f32 (1,1,26,26)=2704B because
the dilation is Conv+Mul (f32-forced). Trick #2 replaces Conv-dilation with MaxPool-dilation
(reach=Min(Or(MaxPool[1,3],MaxPool[3,1]),bg)) which is u8-safe -> 676B/plane: 6*2704=16.2K
drops to 6*676=4K, ~+0.31 to ~33K. Keep the SMART border-seed (blocked-4-ways) logic; only
swap the flood arithmetic Conv->MaxPool + cast the flood/seed chain to u8. Combine the two
pools with bool Or (NOT fp16 Max — local gap). MODERATE EV (+0.3), real but below the recolor
wins; pursue when higher-value veins are dry. Same vein: t198/t148/t131 (flood/fill),
t110/t017/t025 (clear_colors -> dump_net for fat collapsible nets).

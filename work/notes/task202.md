# task202 — band anomaly-projection (33080 -> 31247, +0.06, claude-derive, FRONTIER-UNBANKED)

VARIABLE size (up to 30x30 representable; 37/267 examples are >30x30 and unrepresentable -> skipped by
the grader too, so "230/267" in the ORT loop = 230/230 evaluable, scorer ready=True). same palette,
in-place. FALSE-DRY: the 2 prior "dry" passes were OpenRouter-402 infra failures; the only adoption was
a trivial golfsearch nudge 33116->33080 (gain 0.001) = effectively VIRGIN/uncracked.

## RULE (numpy 267/267, both color-band and contiguous-band forms agree)
The grid is parallel SOLID-color bands, either ALL-horizontal (each row monochromatic) or ALL-vertical
(each col monochromatic). Each band has 0-anomaly cells. Each anomaly projects a full 0-LINE across the
band's THICKNESS, at the anomaly's position along the band's LENGTH:
  - horizontal bands: anomaly at (r,c) -> fill column c for ALL rows of r's color-band.
    out0(r,c)=0 iff column c has an anomaly somewhere in row r's band.
  - vertical bands: symmetric (project the anomaly's row across the band's columns).
Anomalies are always color 0; band colors nonzero. Orientation split: 138 horizontal / 129 vertical.

## BUILD (31247; opset 14, f16) — the projection is a QUADRATIC FORM, no per-color planes, no Where
- Vp1 = Conv1x1(input, [1..10]) = value+1 plane (in-grid color+1 in 1..10, off-grid 0). Cast f16.
- A = (Vp1==1) = anomaly mask (in-grid color-0 cells). reshape (1,30,30).
- rowMask/colMask[k,*] = ReduceMax(input over W / over H); Slice nonzero channels 1..9 -> (1,9,30).
- orientation horiz = max_r (sum_{k=1..9} rowMask[k,r]) <= 1  (rows monochromatic). FOLD it into the
  masks: rowMaskS = rowMask*horiz, colMaskS = colMask*(1-horiz) -> the inactive chain becomes 0.
- HORIZONTAL proj  out0h = rowMaskS^T @ (rowMaskS @ A)  via TWO 2-operand einsums
    M1 = einsum('nkr,nrc->nkc', rowMaskS, A);  out0h = einsum('nkr,nkc->nrc', rowMaskS, M1).
  VERTICAL proj    out0v = (A @ colMaskS^T) @ colMaskS  (the transpose chain).
  out0 = out0h + out0v  (exactly one nonzero) ; projMask = out0 > 0.5.
- output value: outVp1 = Vp1*(1-projMask) + projMask  (projected/anomaly cell -> 1 => color 0).
  uint8 re-onehot Equal(arange(1,11)) (off-grid Vp1=0 matches no channel) -> free output.

## WHY ONLY +0.06 (floors ~31K, near the current fat net): the rule needs ~12 medium 30x30 planes
(value plane, anomaly, 2 matmul-chain outputs, combine, projMask, notProj, kept, outVp1) + f32 cast
sources (Conv/ReduceMax output f32, must Cast to f16 = the f32 original stays named ~6000B overhead).
CROP DOESN'T HELP: evaluable grids span the full 30x30 (max representable), so there's no small static
crop. The current 33080 net is fat for the same structural reason. The peer "floor 12419" is from
SIMPLER tasks (task306 period @16434) and is NOT achievable for this projection. Adopted as
FRONTIER-UNBANKED (+0.06) -> batch into a verify round riding a bigger win (cf. 302 rode r120).

## NEW primitive (findings.md): BAND-PROJECTION-as-QUADRATIC-FORM. "Spread each anomaly across its
solid-color band" = Mask^T @ Mask @ A, where Mask[k,line]=line has color k (per-row or per-col), A=the
anomaly mask. Two 2-operand einsums; Mask^T@Mask is the same-band indicator (lines sharing a color).
Select orientation by FOLDING horiz into the masks (rowMaskS=rowMask*horiz) and ADDING the two chains
(no (30,30) select planes). Same family as task355's rowHas@OUT@colHas region-score.

## HIDDEN-SET: parallel solid bands + sparse color-0 anomalies, project across band thickness. The
quadratic-form rule is principled and held 267/267 (all evaluable incl arc-gen), so hidden-safe.

## u8-TAIL GOLF (2026-06-14, claude-derive): 31247 -> 25848 (+0.19). The prior "floors ~31K"
verdict above was WRONG — it kept the value/projection/output TAIL in f16. That tail carries only
small integers (value plane {0..10}, projection mask {0,1}), so it casts cleanly to UINT8 (byte-exact,
230/230). Changes (scratch_task202_u8.py): Cast Vp1_32 f32->u8 (not f16); projMask cast bool->u8;
notProj=Sub(1u8,projU), kept=Mul(Vp1u8,notProj), outVp1=Add(kept,projU) all u8; output=Equal(outVp1u8,
pal_u8) drops the separate outU cast (outVp1 is already u8). Saved ~5400B (Vp1/projF/notProj/kept/outVp1
1800->900 each + outU 900 eliminated). ORT 1.23.2 confirmed has u8 Sub/Mul/Add/Equal/Cast kernels.
WHAT STAYS: the einsum chain (Ar, rowNz*, M1/M2, out0h/out0v/out0) MUST be f16 (no u8 MatMul/Einsum
kernel); the f32 input-coupling planes (Conv value plane 3600 + 2 ReduceMax band masks 1200 each) are
forced f32. The membership reformulation (rowColor==rowColor -> [30,30] f16 matrix @ A) is WORSE: the
f16 [30,30] membership (1800 ea) costs more than the current [9,30]-intermediate chain. NEAR-FLOORED ~25K.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 25848→21025 (+0.207 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: ReduceMaxx6, Castx3, Slicex3, Reshapex3, Greaterx3, Wherex3, MatMulx2, Transposex2, ReduceSumx2, Andx2
- working mem by dtype: f16:12244B, f32:6000B, bool:2761B
- dominant tensor: bg4 [1, 1, 30, 30] f32 (3600B)
- optimization landed on: low-precision f16 planes; works on ~1x1 crop, Pad to 30 (output-free); reduced-channel intermediate C=1; reduction-based feature extraction

# task321 — first-nonzero overlay of 3 panels (cost 5411 -> 1850, +1.07) [claude-derive]

Rule (verified 267/267): fixed 4x14 input = three 4x4 panels at cols 0-3 / 5-8 / 10-13 (separated by
color-2 columns 4 and 9). Output 4x4 = first-NONZERO overlay with priority P1 > P2 > P3:
out[i,j] = P1[i,j] if !=0 else P2[i,j] if !=0 else P3[i,j].

## Construction (value space; the win is two tricks)
- extract 3 value panels Va,Vb,Vc = Einsum('nkij,ck,pi,qj->ncpq', input, w10, E03, Ecols) -> (1,1,4,4)
  each (channel-contracted -> each cell = its color value).
- overlay first-nonzero in value space: inner = Vb + (Vb==0)*Vc ; Vout = Va + (Va==0)*inner  (f16).
- re-one-hot: Vout+1 (bg 0 -> 1), Cast UINT8, Pad (1,1,4,4)->(1,1,30,30) uint8, Equal vs [1..10].

cost 1850 (params 390, memory 1460). The 900B uint8 pad dominates; everything else is tiny 4x4 planes.

## TWO KEY TRICKS (both general)
1. **FIXED selectors as INITIALIZERS, not computed intermediates.** When the input size and the
   extracted regions are CONSTANT (fixed-grid task), the selection matrices are constants -> store
   them as initializers (eye(30)[a:b]) costed as `params` (element COUNT) instead of building them
   with Equal(iota,offset) which costs f32 MEMORY (a (4,30) selector = 120 params vs 480B + 120B bool).
   This roughly HALVED the cost here. Use for ANY fixed-grid crop/extract; reuse one E03=eye(30)[0:4]
   for rows AND panel-1 cols. (Data-located crops like [[task300]]/[[task039]] still must compute selectors.)
2. **UINT8 value-Pad halves the pad.** A small value plane re-one-hotted via Pad: cast Vout+1 to uint8
   (colors 1..10 fit), Pad uint8 (900B) instead of f16 (1800B), Equal vs uint8 palette [1..10]. The
   only cost of a small fixed-grid same-region value output is then 900B.

## Reusable: FIRST-NONZERO OVERLAY (priority merge of N planes). Vout = V1 + (V1==0)*(V2 + (V2==0)*V3...).
Pure value-space, no Where. Composes for any "stack panels, first/last nonzero wins" task. Pairs with
the fixed-selector-initializer trick whenever the panels sit at constant positions.

## Hidden-set assumptions
Fixed 4x14, 3 panels at constant cols, priority order P1>P2>P3 (held 267/267). arc-gen covers panel
contents and which cells are filled.

<!-- team-merge-note -->
## team-merge adoption (2026-06-16): cost 1850→1203 (+0.430 pts)
Adopted byte-exact net from `submission-from-team/` (local train+test+arc-gen exact; opset 13).
- ops: Castx4, Andx4, Slicex3, Notx3, Concatx1, Padx1
- working mem by dtype: f32:832B, bool:320B
- dominant tensor: region_f [1, 10, 4, 4] f32 (640B)
- optimization landed on: low-precision bool planes; works on ~4x4 crop, Pad to 30 (output-free)

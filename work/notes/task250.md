# task250 — markers snap to the 2x2 block's ring (11940 -> 4571, +0.96, claude-derive)

FIXED 10x10, colors {0,2,5}. MISSING from canon. The 3 prior "dry" passes were harness-llm/golfsearch
OpenRouter-402 failures (FALSE dryness; the old fat net used "48 And chains + Where"). 265/265.

## RULE (numpy 265/265)
One 2x2 block of color 2 (always exactly 2x2). Scattered color-5 markers. Each marker SNAPS to the
cell adjacent to the block in its own direction:
  snap_row = clip(r, br-1, br+2),  snap_col = clip(c, bc-1, bc+2)   ; (br,bc) = block top-left.
The block is kept; markers move to the snapped cells. Zero marker collisions in data (each lands on a
distinct ring cell, and never onto the block — a marker in the block's row+col span is impossible).

## BUILD (4571 = 59p + 4512m; opset 14, f16) — separable snap via runtime SELECTION MATRICES
- two = Slice(input ch2); five = Slice(input ch5). br = ReduceMin(iotaH + BIG*(1-rowHas2)) where
  rowHas2 = ReduceMax(two over cols); bc likewise.
- clip via Relu (NOT Clip — local ORT lacks the fp16 elementwise Min/Max kernel Clip would use):
    clip(x,lo,hi) = lo + Relu(x-lo) - Relu(x-hi).            (Relu f16 IS available)
  clipped_r = clip(iotaW, br-1, br+2)  (1,1,1,10) ; clipped_c = clip(iotaH, bc-1, bc+2) (1,1,10,1).
- Rsel[r',r] = Equal(iotaH, clipped_r) ; Csel[c,c'] = Equal(clipped_c, iotaW)  (each (1,1,10,10)).
- snapped = MatMul(MatMul(Rsel, five), Csel)  -> markers moved to ring cells. Greater(.,0.5) to clip.
- outval = 2*two + 5*snapped ; uint8 Pad-99 re-onehot Equal(arange(0,10)).

## REUSED primitive: SELECTION-MATRIX TRANSPORT (task351/109 vein) generalizes from fixed offsets and
mirrors to ANY per-axis index remap f(i): build Rsel[i',i]=Equal(i', f(i)) and Csel similarly, then
out = Rsel @ X @ Csel moves/duplicates/clips cells in two MatMuls. Here f = clip-to-ring. A separable
2-D move (snap/translate/clamp/mirror, where the new row depends only on the old row) is ALWAYS two
selection matmuls — no ScatterND, no Loop, no per-marker logic.
## NEW sub-primitive (findings.md r124): CLIP via Relu = lo + Relu(x-lo) - Relu(x-hi) (f16-safe
substitute for Clip when the ORT fp16 Min/Max kernel is missing); a clipped index in a selection
matrix = "snap every cell to the nearest cell of a target box."

## HIDDEN-SET: one 2x2 color-2 block, color-5 markers snap to its 8-ring by clip, no collisions.
Principled, 265/265 incl arc-gen.

# task359 — per-axis MODE denoise (row- or column-banded)

**DONE: 20542 → 8068 (+0.93, claude-derive, r78-pending). 266/266 exact.**
Build `scratch_task359_axismode.py`. Variable size up to 15×15, palette 1-9.
(Phantom-dry: only prior pass was a harness-llm build fail.)

## Rule (numpy-verified 266/266)
Input is a grid of solid colour BANDS — either VERTICAL (each column one colour)
or HORIZONTAL (each row one colour) — corrupted with sprinkled single-cell noise
of other colours. Output denoises: every cell becomes the **majority colour of
its band line**. Orientation differs per example (row-banded OR column-banded);
must be detected. (col-mode alone 126/266, row-mode alone 140/266, either 266/266.)

## ONNX construction (no crop, no 30×30 f32 plane — ~8K)
The input is ALREADY one-hot, so per-line colour counts are free ReduceSums:
- `cc = ReduceSum(input, axis=2)` → (1,10,1,30) per-COLUMN colour counts.
- `cr = ReduceSum(input, axis=3)` → (1,10,30,1) per-ROW colour counts.
- majority colour per line: `ArgMax(·, axis=1)` (lowest colour index on tie — matches
  np.argmax). Cast to f16.
- orientation: `score = ReduceSum(ReduceMax(counts, axis=colour))` = total per-line
  coherence. **row-banded iff rowscore > colscore** (0 ties across 266).
- selected colour per cell: `Where(selrow, rowcolor(1,1,30,1), colcolor(1,1,1,30))`
  — the Where BROADCASTS the two orthogonal vectors to (1,1,30,30) in one node (no
  Expand needed).
- in-grid mask WITHOUT a 30×30 f32 plane: per-axis fill counts
  `rowfill=ReduceSum(cr,axis=colour)`, `colfill=ReduceSum(cc,axis=colour)`, then
  `ingrid = And(rowfill>0, colfill>0)` broadcasts (1,1,30,1)&(1,1,1,30)→(1,1,30,30).
- `selm = Where(ingrid, selected, -1)` (out-of-grid sentinel −1 matches no palette
  colour); `output = Equal(selm, pal(1,10,1,1))` re-one-hots directly to output (free).

## Hidden-set assumptions
- Each example is cleanly row- OR column-banded; noise is a strict minority per line
  (majority = band colour); grid fully colour-filled (no interior 0s); ≤15×15.
  All verified across 266. Principled denoise rule — low hidden-set risk (NOT a wall).

## Reusable trick (added to findings.md)
PER-AXIS MODE / MAJORITY-VOTE: the input one-hot makes per-line histograms a free
ReduceSum over a spatial axis; ArgMax over the colour axis = the per-line mode;
ReduceMax-then-ReduceSum over a line = its coherence (for orientation selection).
Build a broadcast in-grid mask from two per-axis fill vectors (And of row>0 & col>0)
instead of a 30×30 ReduceSum — keeps every spatial intermediate single-channel.

Build: `scratch_task359_axismode.py`.

## u8 value-chain golf — 8068 → 6208 (+0.2621, claude-derive, r154 queue). 266/266.
`scratch_task359_u8.py`. Pick dominant row/col color (ArgMax over the bigger-score axis), fill in-grid,
-1 elsewhere. LOCKS f32: cc/cr/ccm/crm/colscore/rowscore/rowfill/colfill — all ReduceSum/ReduceMax
(no u8 kernel, scores >255), off the value path (feed Greater→bool selectors). RECOVERED u8 (colors
0..9): crcf/cccf=Cast(ArgMax i64→u8) [were f16]; selc=Where(selrow,..) 1800→900; selm=Where(ingrid,
selc,**sent99**) 1800→900. NEGATIVE-SENTINEL SWAP: neg1=-1 → u8 99 (both miss pal=[0..9] in final
Equal ⇒ byte-exact). pal→u8, half32 stays f32. The r143 negative-sentinel→u8 sub-lever; clean +0.26.

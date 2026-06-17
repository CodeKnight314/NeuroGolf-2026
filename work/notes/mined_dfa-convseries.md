# Mined: scottweeden/neurogolf-trace-language-dfa-solvers + massimilianoghiotto/convolution-series-part-4

Sources:
- `tmp/kernel_src/scottweeden__neurogolf-trace-language-dfa-solvers/neurogolf-trace-language-dfa-solvers.ipynb`
- `tmp/kernel_src/massimilianoghiotto__convolution-series-part-4/convolution-series-part-4.ipynb`

## 1. PER-TASK RECIPES (target-list coverage: NONE direct)

**Bottom line: neither notebook contains an explicit build for any of our 60 target tasks.**
- Conv-series part 4 builds exactly ONE task: **task258** (not in target list). Its recipe (cell 9):
  single `Conv` node writing `output` (Mem=0), `kernel_shape=[1,3]`, `pads=[0,1,0,1]`, **`group=2`**,
  W shape (10,5,1,3) with 7 nonzeros — out0(black)=4·in0(ctr) −2·in1(L) −2·in1(R), out1(blue)=2·in1(ctr),
  out2(red)=2·in1(L)+2·in1(R); biases [−1,−1,−3,−1,...]. 150 W + 10 B = **160 params, 19.925 pts**.
  Our canon task258 is ALREADY 160 — no gain, recipe confirmed optimal-ish for that family.
- DFA notebook has only 5 *parameterized generic* builders (cell 5): identity (Conv1×1), blanket recolor
  (Slice/Where/Concat), kronecker (h²×w² fractal), symmetry quadrupling (2h×2w mirror), "gravity"
  (actually downward smear via MaxPool). I ran its detectors against all 60 targets locally:
  **zero matches** for kronecker / symmetry-quad / smear-down; the 21 "recolor-pair" hits
  (157,255,101,76,191,349,367,204,118,243,198,66,2,280,363,187,219,251,23,145,382) are *conditional*
  changes a blanket recolor cannot reproduce — its own `verify()` would reject them. No recipes to lift.
- The DFA framework itself (cells 3, 9) is process theater (a state machine over pipeline phase names);
  its score comes from BLENDING attached public .onnx bundles, not from its builders. Its builders are
  emitted at **opset 12 / Resize-11 attrs**, i.e. not even submission-legal under the opset-10 rule.

## 2. NEW TECHNIQUES (not in our playbook)

### a) Conv `group` attribute → divide weight params by G  (conv-series cells 6–11)
- Weight shape becomes `[O, I/G, kH, kW]`; groups are CONTIGUOUS channel blocks (G=2 → chans 0-4 | 5-9;
  G=10 = depthwise). Works at opset 10 (group is opset-1+).
- Cost math (kernel 1×3, 10→10 chans): G=1: 300W+10B=310 (19.263 pts) → G=2: 160 (19.925) → G=5: 70 → G=10: 40.
  For our cheat-sheet 10×10×1×1 Conv (100 params): G=2→50, G=10 (depthwise, per-channel only)→10.
- Constraint: all interacting colors must sit in ONE block of size 10/G (e.g. 258 needs 0,1→2, all in 0-4
  so G=2 works; G=10 would not). ARC colors 0-2 (black/blue/red) interacting is the common lucky case.
- I scanned all `work/best/*.onnx`: **no existing Conv has block-diagonal groupable weights**, so no
  retrofit wins today — this is a lever for NEW single-Conv nets near the params floor (sub-1000-cost
  tasks), where −150 params ≈ +0.6–0.7 pts. Add to playbook for future micro-Conv constructions.

### b) One-op directional smear via asymmetric-pad MaxPool  (DFA cell 5, `make_gravity`)
- `MaxPool(X, kernel_shape=[h,1], pads=[h-1,0,0,0], strides=[1,1])` = running max from the top
  → every cell becomes max(itself, everything above) = **downward ray/smear in ONE node** for all 9
  color channels at once. Flip pad side for upward (`pads=[0,0,h-1,0]`), use kernel `[1,w]` for
  horizontal. Compare playbook's log-shift OR chain (~4 shifts + 3 Max/Or = ~7 full-grid
  intermediates ≈ 7×36000 B fp32); MaxPool does it with ONE (1,9,h,w) intermediate (≤32400 B fp32,
  ≤16200 fp16) — roughly a 5–7× memory cut on any "extend to edge / beam / drip" stage.
- CAUTION: our local-ORT fp16 Max/Min footgun — MaxPool is a different kernel than elementwise
  Max so it may run on fp16, but gate-check before relying on it; safe fallback is fp32 MaxPool.
- Their full "gravity" graph also recovers background as `1 − ReduceMax(FG)` (we have that) and is
  NOT true falling-gravity (it smears, doesn't compact) — only use for smear/reach semantics.

### c) Kronecker/fractal product via Tile + nearest Resize  (DFA cell 5, `make_kronecker`)
- For out = input ⊗ occupancy(input) (h×w → h²×w² fractal tasks):
  `Tile(I,[1,1,h,w])` → (1,10,h²,w²) grid of copies; `Resize(M, scales=[1,1,h,w], nearest)` upsamples the
  (1,1,h,w) occupancy mask to block-mask; `Mul` selects blocks. Background ch0 = `TI_0·UM + (1−UM)`.
  Opset-10 `Resize` (X, scales; mode='nearest') has exactly the asymmetric/floor semantics needed —
  drop the opset-11 attrs they used. For h=w=5: Tile out 6250 elems = 25000 B fp32 / 12500 fp16;
  whole graph ≈ 4 small intermediates — beats any MatMul reshuffle for fractal tiling. None of our 60
  targets are fractal, but file under construction patterns (and generally: **nearest Resize with integer
  scales = zero-param upsample-by-k**, no Gather index initializers).

### d) Mirror-quadrupling assembly (DFA cell 5, `make_symmetry`) — mostly known
- 2 flip `Gather`s (reusing one reversed-index initializer per axis) + 3 `Concat`s builds the
  [[I, flipH],[flipV, flip180]] 2h×2w output, final `Pad`→output (0 mem). Only marginal novelty over
  our gather-flip entry: Concat-quadrant assembly keeps all intermediates at h×w size.

### Non-techniques (skip): their `cost_est` counts only `value_info` (wildly wrong); `fp16_surgery`
casts the graph INPUT to fp16 (submission-illegal — input must be fp32 (1,10,30,30));
`symbolic_reparameterization` is an empty placeholder; `cast_elimination`/`dim_scrub` are trivial.

## 3. AUDIT INTEL
- **No hidden-set / "fails private" claims in either notebook. Zero quota-saving task flags.**
- Risk signal: the DFA notebook's blender accepts any attached bundle's net after verifying on
  **train examples only** (cell 9: `verify(bm, task.get('train', []))` — no test, no arc-gen, despite
  the DFA narrative). Any scottweeden-derived submission.zip floating around is therefore unaudited
  and likely contains hidden-set overfits — do not blend from it without our own gate.
- Conv-series part 4's actual submission (cell 13) is a verbatim re-zip of the dataset
  `alessandrodaldossi/ds-ng26` — i.e. that dataset IS their score source; the notebook's own
  task258 build is pedagogical. No per-task warnings given.

## 4. COMPANION REFS WORTH FETCHING
- **`alessandrodaldossi/ds-ng26`** (Kaggle dataset): full 400-task .onnx bundle, used verbatim as the
  conv-series submission — fetch and diff per-task costs vs our canon (cheap blending candidates).
- Notebooks, same author/series (each hand-derives one Conv solution):
  `massimilianoghiotto/convolution-series-part-1` (kernel size & bias),
  `massimilianoghiotto/convolution-series-part-2` (padding),
  `massimilianoghiotto/convolution-series-part-3` (stride).
- Author leads from part-4 acknowledgments (active NeuroGolf notebook authors to mine):
  cdeotte, kojimar, konbu17, mirzayasirabdullah07, nadeembinshajahan, octaviograu,
  rauffauzanrambe, seddiktrk, yash9439.
- `github.com/sweeden-ttu/agent-trace-language` — framework only, no solver value.
- `massimilianoghiotto/neurogolf-convseries-part2-supportvideo` — just an mp4, skip.

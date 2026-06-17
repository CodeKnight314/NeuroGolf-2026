# NeuroGolf construction playbook (opset-10)

Proven, reusable construction techniques. USE THESE before re-deriving from scratch.
The CURATED CORE below is human-maintained; the LEARNED section at the bottom is
auto-appended by solved agent runs. Treat LEARNED entries as hints (they each cite the
task that proved them), the CORE as reliable.

## Cost levers (this is the whole game: cost = params + intermediate-tensor bytes)
- A single node whose output is named `output` has **0 memory**. Structure the graph so the
  LAST op produces `output`. Each extra (1,10,30,30) float intermediate = 36000 bytes.
- **Memory-free channel assembly:** `Concat` into `output`, filling empty channels with ONE
  reused (1,1,30,30) zero initializer (initializers are counted ONCE in params no matter how
  many node inputs reference them → ~900 params, 0 memory). Avoid building (1,10,30,30) via
  outer-product muls (that's 36000 bytes each).
- **Work in the grid window:** `Slice` to the NxN content up front so every intermediate is
  ~9x smaller (900 vs 8100 elems); `Pad` back to 30x30 only as the FINAL node.
- Constants → initializers (params, memory-free). Reuse one constant across many inputs.
- Minimize the COUNT of (1,*,30,30) intermediates: fold ops; keep coordinate/column/scalar
  corrections 1-D and let broadcasting do the work until the last per-cell op; reuse shared
  sub-results (compute once).

## Heavy golf levers (proven shrinking 10 bloated solutions ~10–660×)
- **float16 intermediates HALVE memory.** memory = elements × dtype_itemsize, so compute
  intermediates in **float16** (itemsize 2, not 4): every (1,10,30,30) drops 36000 → 18000 bytes.
  The graph `output` must be float32 (the final node auto-casts), but everything upstream can be
  float16 — make coordinate/mask/constant initializers float16 too. Safe for 0/1 masks, comparison
  results, coords ≤30, small-integer arithmetic; keep values in float16's exact-integer range
  (|x| ≤ 2048 — beware large sums/products/reductions over many cells). (task036, task022, task017.)
- **Separable output = per-row ⊗ per-column, combined in the FINAL op.** If `output[·,r,c]` factors
  through a row-function and a column-function, build a per-row tensor (1,C,30,1) and a per-column
  tensor (1,C,1,30) from tiny 1-D reductions/constants, then combine them in the LAST op
  (`Greater`/`Less`/`Mul`/`Add`). The broadcast makes the (1,10,30,30) `output` directly — the only
  big tensor, and it's memory-free. Whole transforms can collapse to ONE `Greater(per_row, per_col)`.
  (task032 per-column gravity 1.05M→8k; task013 388k→21k.)
- **MatMul = one spatial contraction (replaces loops / iterated conv).** A sum over all H·W positions
  — overlay objects at anchors, correlate two channels, route a map into channels — is a single
  `MatMul`: `Reshape` the relevant channels to (C, H·W) and multiply by a constructed (H·W, K) matrix.
  Replaces multi-step full-grid pipelines with one op. (task022 overlay-at-anchors, task035/025/009/017.)
- **Recover background cheaply:** when ≤1 color is on per cell, `channel0 = 1 − Σ_{c≥1} Clip(chan_c,0,1)`
  — derive bg from the colored channels instead of computing it separately.
- **META-LESSON:** the dominant bloat source is a multi-step full-grid (1,*,30,30) pipeline when the
  transform is actually SEPARABLE (per-row⊗per-col), a SINGLE CONTRACTION (MatMul), or ONE broadcast
  comparison. Look for those forms FIRST, and compute in float16.

## Encoding facts (free information in the one-hot tensor)
- The grid is color 0 in the background, so **input channel 0 = "background within the grid"**
  — a FREE in-grid mask (Slice channel 0). `allocc = ReduceMax over all 10 channels` = 1 on the
  grid region, 0 on padding. **Grid bounds / N ARE recoverable** this way (a common misconception
  that they aren't). `figocc = allocc - ch0` = the colored (non-background) cells.
- The grader thresholds `output > 0`. You may output RAW values (>0 in the hot channel, ≤0
  elsewhere) — you don't need exact 0/1.

## Construction patterns
- **Bbox / first-nonzero:** occupancy = ReduceMax over colored channels (Slice off ch0);
  first nonzero index = `ArgMax(occ_1d)` (opset-10 ArgMax returns the FIRST max); last = `ArgMax(occ*arange)`.
- **Data-dependent shift/crop:** `Gather` with constructed index vectors (`idx = origin + arange`),
  or `Slice`-then-`Pad` (cheaper for translations — keeps intermediates ≤ grid). Build int index
  vectors in float (Clip is float-only), `Clip(0,N-1)`, then `Cast`→int64 for Gather.
- **Reflect / transpose about a data-dependent center:** `Gather(X, idx, axis=W)` with
  `idx[c] = (c0+c1) - c`; diagonal via `Transpose` then axis Gathers.
- **Ray to the grid edge / connect two points:** `reach_d(mask) = OR over s∈{1,2,4,8} of shift(mask, s·d)`
  (doubling fills a ray to the edge in ~log steps). Segment between two same-colored points =
  `reach_dir ∩ reach_opposite` (↘-pairs: DR∧UL; ↙-pairs: DL∧UR; pick the axis per channel by
  whether the pair shares row−col).
- **Object/region detection without connected-components:** densest k×k object =
  `ArgMax(Conv(occupancy, ones(k,k)))`; build its box mask at the data-dependent center via
  `Less(Abs(rowgrid-cy), k/2+.5)` × the column version.
- **Route a spatial mask into a data-dependent channel:** `mask(1,1,H,W) · chan_sel(1,10,1,1)`
  broadcasts. To add a drawing to color k and clear background: `output = input + draw·(sel_k − ch0_onehot)`.
- **Select a channel by cell-count:** `cnt = ReduceSum(input, axes=[2,3])`; single-cell color =
  `Greater(cnt,.5)·Less(cnt,1.5)`; multi-cell = `Greater(cnt,1.5)·notch0`.
- **Parity / even-odd:** `Mod(x, 2.0)` with `fmod=1` (opset-10) gives integer parity directly.
- **min over 4 coords, separably:** `min(r,c,N-1-r,N-1-c) = min( min(r,N-1-r), min(c,N-1-c) )`
  — the two inner mins are 1-D, so only the final `Min` is full-size (one big tensor not three).
- **Direction from one object to another = bbox relationship, NOT centroid** (`+1 if other_min>this_max,
  −1 if other_max<this_min, else 0` per axis); centroid sign is wrong for off-center shapes.

## Variable-size output + data-dependent routing (task201, task238 — both rescued from "infeasible")
- **A variable output size (dims depend on the data) IS static-expressible — DON'T reach for dynamic
  shapes (banned, and ORT rejects them: "could not be measured").** Compute the output dims as scalars
  `oh,ow` from a data-dependent bbox, build `inField = (ROW<oh)·(COL<ow)` (1,1,30,30), and multiply the
  final output by it. Everything outside the `oh×ow` TOP-LEFT rectangle is all-zero across channels →
  the grader's decoder strips trailing all-zero cols then rows → the grid comes out the right size.
  Stay on the full 30×30 grid the whole time; this mask does the sizing.
- **Framed / multi-region output = disjoint spatial masks × per-channel one-hot color selectors.** Each
  region (edges / corners / interior) is a (1,1,30,30) 0/1 mask from coordinate comparisons on the
  data-dependent bounds; multiply by a (1,10,1,1) one-hot color vector → broadcasts to (1,10,30,30) with
  that color in one channel; `Add` the regions (disjoint ⇒ no overlap). Masks = static skeleton × dynamic
  boundary, e.g. `topEdge = (ROW==0)·(COL>=1)·(COL<=ow-2)`.
- **Read a cell's color one-hot at a data-dependent position:** `sel = (ROW==r)·(COL==c)` (1,1,30,30),
  then `ReduceSum(input·sel, axes=[2,3])` → (1,10,1,1) one-hot of that cell's color (e.g. a frame's edge
  color `g[rmin+1, cmin]`).
- **Shift a region to the top-left by a data-dependent offset** = two Gathers, `idx = Clip(arange(30) +
  (bbox_min−1), 0, 29)` cast int64 (axis 2 rows, axis 3 cols).
- **Conditional flip = a different gather index, NOT a `Where` on tensors.** Horizontal flip of a shifted
  region: `idx_c = flip·(c1+1−arange) + (1−flip)·(arange+c0−1)`, `flip` a 0/1 scalar reshaped to (1,).
  One Gather does shift-or-flip-and-shift.
- **Per-channel geometry keeping the channel axis** (count/extent/centroid as (1,10,1,1)) makes a whole
  per-color decision a few broadcasts, no per-object loop: `cnt=ReduceSum(input,[2,3])`; row-extent via
  ReduceMin/Max over axis 2 of `30+(ROW−30)·(rowsum>0)`; `centroid = ReduceSum(ROW·rowsum, axis2)/Max(cnt,1)`.
  task238 classified 4 line "bars" (horiz vs vert by extent) and assigned each to an edge (same-side
  near/far swap → scalar branch flags × per-channel `nearer = 2·d ≤ Σd`) entirely this way.
- **Methodology for 150+ node graphs:** write a numpy twin using the SAME ops/broadcasting and verify it
  266/266 BEFORE translating node-for-node — black-box debugging a 200-node graph is brutal; the twin
  localizes the bug to one stage. (Both builders have a `*_faithful.py` twin.)

## opset-10 gotchas
- `Clip` is FLOAT-only (min/max are attributes); `Min`/`Max` don't take int.
- No `GreaterOrEqual`: emulate `a≥b` as `Not(Less(a,b))`.
- `Equal` needs int/bool inputs — use float `Greater`/`Less` instead. **Integer equality** `x==k`
  (k a data-dependent scalar, x integer-valued) = `Less(Abs(x−k), 0.5)`; `x>=k` = `Greater(x, k−0.5)`.
- `Slice` takes INT64 index INPUTS (starts/ends/axes); `Pad`/`Clip`/`Reduce*`/`ArgMax` use ATTRIBUTES.
- `ArgMax` returns the FIRST maximum (first occurrence).
- For complex graphs, build the ModelProto directly with `onnx.helper` in run_python and score via
  `lab.scorer.evaluate` — faster than the spec JSON.

## Infeasible signatures (don't burn turns — write_handoff)
- Connected-component labeling / flood fill; a data-dependent convolution kernel (pattern used as a
  stamp); per-object cross-matching; packing objects by cumulative size. opset-10 can't express these.
- **Largest-rectangle / maximal-submatrix search** (e.g. "find the largest all-two-color sub-rectangle")
  — needs enumeration + histogram/stack DP; no opset-10 mechanism. BUT don't over-apply the CC label:
  a "frame + crop + reframe", a per-color bbox decision, or a single uniform recolor is NOT a component
  problem — see the variable-size-output section (task201/238 were waved off as infeasible but weren't).

## OPTIMIZE-mode: rebuilding a bloated TRAINED net cheaper (the cost is MEMORY, not params)
The current solution is a fat trained net dominated by full-grid `(1,10,30,30)`=36KB intermediates.
DERIVE the true rule (check_rule), then build the MINIMAL construction. Key cost-floor facts:
- A same-size or grow rule needs ≥1 data-dependent full-grid (1,10,30,30)=36KB intermediate → ~14.5pt
  FLOOR. If your construction can't beat the current cost, write_handoff — don't ship a non-improvement.
- **GATHER-TO-SMALL-K beats the floor for crop/extract (output smaller than input).** Do NOT shift the
  object to top-left on the full 30×30 (that makes a full-grid intermediate). Instead localize the bbox
  top-left (r0,c0 via ReduceMax-projection + ArgMax), build a length-K index `idx=Clip(r0+arange(K),0,29)`
  (clip in float: Cast→Clip(min,max attrs)→Cast int64), then `Gather(input,ridx,axis=2)`→(1,10,K,30),
  `Gather(...,cidx,axis=3)`→(1,10,K,K) — intermediates are K×K-SMALL — operate there, `Pad` back to 30×30
  as the final `output`. K = (max output H/W over the benchmark)+3. PROVEN task290: 96k→29k cost, +1.2pts.
- **Color-swap of the 2 colors in a region:** `out_c = present_c·(objmask − in_c)` where
  present_c=Greater(ReduceSum(in_c,[2,3]),0.5) zeroed at ch0, objmask=ReduceMax over ch1-9. Swaps A↔B.
- **fp16 is exact for YOUR mask/int constructions** (0/1 masks, sums ≤2048, coords ≤30) — unlike the
  trained net. But the input boundary Cast costs ~18KB, so fp16 only nets a win when interior ≫ 36KB.
- Keep initializers small + reuse one shared zero/scalar (build_final auto-dedups + scalarizes uniform
  inits, but clean inits help). A single op whose output is named `output` has ZERO memory.

## Session intel 2026-06-10 (Kaggle-probe-verified facts — exploit these)
- **OPSET <=14 IS LEGAL** (probe-confirmed on the live grader; the opset-10 rule only binds the
  spec-compiler path). When building via run_python + onnx.helper, set opset 14 and use:
  float `Equal` (11), `GreaterOrEqual`/`LessOrEqual` (12), `CumSum` (11) — gravity/prefix fills,
  `ScatterND` (11) — stamping, `Pad`-11 (dynamic pads INPUT), `Clip`-11 (tensor min/max),
  `Resize`-11, `GatherND` (11), `Trilu` (14). Still banned: Loop/Scan/NonZero/Unique/Compress/
  Sequence*. ir_version=10.
- **CC-LABELING IS FEASIBLE** (the Infeasible list above is WRONG about flood-fill/components):
  labels = Neg(iterate k x [MaxPool(3x3, strides=1, pads=[1,1,1,1]) -> Where(mask, pooled, -999)]
  over Where(mask, -arange(900).reshape(1,1,30,30), -999)); k~10 covers ARC components.
  Per-component enumeration without Unique: repeat [ReduceMin -> Less(Abs(labels-c),0.5) mask ->
  suppress with +BIG]; counts via ReduceSum.
- **One-op directional smear/ray**: MaxPool(kernel=[h,1], pads=[h-1,0,0,0], strides=1) = downward
  ray-fill for ALL channels in ONE intermediate (use instead of log-shift Or-chains).
- **Single-op whole-task solutions exist** (Kaggle-verified): upscale/stamp = ONE
  ConvTranspose(input, W(10,1,k,k), group=10) -> `output` (0 memory, ~40-90 params); kxk
  neighborhood recolor rules = ONE Conv(input, W(10,1or10,k,k), B) -> `output`. Try these FIRST.
- **Conv group=G divides weight params by G** (group=10 = depthwise) when interacting colors
  share a contiguous channel block.
- Bool/u8 tensors are 1 byte/element: prefer Greater/Less bool masks + Cast late; Cast bool->u8 +
  ReduceMax beats Cast->fp32 + ReduceSum + Greater (4x cheaper).
- Local onnxruntime CANNOT run fp16 Min/Max (kernel gap) — never use them (unverifiable here,
  fine on Kaggle but we ship only what we verify).
- Variadic Sum replaces chains of Add: k-input Sum saves (k-2) x 36000 B.

<!-- LEARNED (auto-appended by solved runs; one line each, newest last). Do not edit above this line. -->
## Learned
- (task173, cost 3129572) For "fill incomplete template center with the same color that appears at the complete center" (or analogous data-dependent recolor), compute a (1,C,N*K) center_color matrix as MatMul(input_reshaped, complete_reshaped^T), then fill_v = MatMul(center_color, incomplete_reshaped). This is two MatMuls pe

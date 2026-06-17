# Mined: octaviograu/6154-71-onnx-rewrites-hand-built-solvers + svanikkolli/arc-nano-engine

Sources:
- `tmp/kernel_src/octaviograu__6154-71-onnx-rewrites-hand-built-solvers/6154-71-onnx-rewrites-hand-built-solvers.ipynb` (cells cited as O#)
- `tmp/kernel_src/svanikkolli__arc-nano-engine/arc-nano-engine.ipynb` (cells cited as N#)

Octavio = the 6154.71 public-LB notebook (manual rewrite ladder on top of jsrdcht 6029 bundle).
Nano-engine = a strategy workbench (audit + template builders), NOT a DSL compiler; demo builds
for tasks 116/129/38 only (none in our target list).

---

## 1. PER-TASK RECIPES (target list)

### task364 (in target list; WALL-adjacent family) — topology recolor, grader-PASSED rule [O14, O15]
Our canon: 76,538 (13.75 pts). Octavio's build: ~154K (13.05) — MORE expensive than ours, so do
NOT adopt his net. The value is the **hidden-set-validated rule** (grader confirmed within 0.01):

Rule (verified 266/266 AND passed Kaggle hidden): per 4-connected component of color 3,
- endpoints = cells with exactly 1 same-color 4-neighbor; turns = cells with n_horiz==1 AND n_vert==1
  (one horizontal + one vertical neighbor, i.e. a 90° bend; degree-2 collinear cells are not turns).
- endpoints >= 3 → recolor component to **2**; elif turns >= 2 → **6**; else → **1**. ch0 passes through.

His construction (O15, reimplementable):
1. mask = Slice ch3; 4 neighbor shifts via Pad(1 side)+Slice crop → up/down/left/right presence maps.
2. n_vert=up+down, n_horiz=left+right, deg4=n_vert+n_horiz; is_end = mask ∧ (deg4==1);
   is_turn = mask ∧ (n_horiz==1) ∧ (n_vert==1).
3. Component labels: `Where(mask_bool, -arange(900).reshape(1,1,30,30)[fp16], -999)` then 10×
   [MaxPool 3x3 stride 1 pads=[1,1,1,1] → Where(mask_bool, pooled, -999)] then Neg → per-cell
   min-index label. (10 iters covers max graph distance; 8-conn pool is OK for this task's shapes.)
4. Per-component sums of is_end / is_turn via ScatterND(reduction='add') histogram of size 1000
   (sentinel 999 lands in unused bucket), Gather(hist, labels_i64) back to per-cell counts.
   **ScatterND-add is opset 16+** — for an opset-10 build replace with K× (ReduceMin → select-mask →
   ReduceSum → suppress with mask·BIG) extraction if component count is bounded (task277 pattern, O9).
5. Output: ch2 = mask∧(count_end>2); ch6 = mask∧¬(count_end>2)∧(count_turn>1); ch1 = remainder;
   Concat [ch0,ch1,ch2,0,0,0,ch6,0,0,0] → output.
If our 76.5K canon for 364 ever fails isolated Kaggle verification, this rule is the principled fallback.

### task158 (target + WALL) — NEGATIVE result only [O17]
"Or-tree restructure on task158 passed local verification but scored **0 LB** on the grader."
No recipe given. Intel: do not restructure 158's existing net with op types it didn't already contain.

### task285 (target + WALL) — audit intel only [O3]
6029 bundle ships an expensive (~1MB) hand-built 285 *because* the cheap public alternatives
(afr1ste 5689 / konbu17) fail the hidden set. Same for 084, 153, 200. No construction given.

No other target-list task has a build script in either notebook. Octavio's other two hand-builds:
- task277 (not target): 3× 8-conn components of color 8; unique-cell-count component → 2, others → 1
  [O8, O9]. His cost 120K; our canon 14.6K — ours wins, but his rule is grader-validated.
  Notably his ID-extraction loop (ReduceMin → Equal-mask → Where-suppress with BIG → repeat) is the
  opset-friendly way to enumerate K component IDs without Unique.
- task330 (not target): 8-conn components of color 5; size==6 → color 2 else 1 [O11, O12]. His 62K;
  our canon 17.7K.

Nano-engine per-task programs (none in target list): task116 = crop h×w, Gather row-reverse,
Concat axis2, Pad back [N21]; task129 = mode-fill: ReduceSum counts → Greater(counts+0.5, ReduceMax)
→ winner channel × area mask [N23]; task038 = 2×2 motif count: 4 shifted Slice views of ch1, 3 Muls,
ReduceSum, threshold against arange+0.5 to draw a count-bar [N25].

---

## 2. NEW TECHNIQUES (not in our playbook)

### A. Connected-component labeling IS expressible (contradicts our "Infeasible signatures" list)
Our playbook lists "connected-component labeling / flood fill" as infeasible. Both notebooks do it
with only opset-10-legal ops [O9, O12, O15, N27]:
```
labels0 = Where(mask_bool, -arange(900) fp16 init, -BIG)        # keep NEGATED to skip per-iter Neg
repeat k: pooled = MaxPool(labels, 3x3, stride 1, pads=[1,1,1,1])  # MaxPool pad = -inf, safe here
          labels = Where(mask_bool, pooled, -BIG)
labels = Neg(labels)        # per-cell min flat-index of its 8-conn component
```
- k = max in-component graph radius across the benchmark (they used 4, 5, 10). Each iter = 2
  (1,1,30,30) intermediates; in fp16 that is 2×1800 B = 3.6KB/iter (labels ≤ 999, fp16-exact).
  10 iters ≈ 36KB; 4 iters ≈ 14.4KB. Crop to grid window first to shrink further.
- 4-conn components: use a plus-shaped pool (two MaxPools 3x1 + 1x3 Min-combined) or verify 8-conn
  pooling is equivalent for the task's shapes (Octavio did the latter for 364).
- Enumerate K components opset-10-legally [O9]: c1=ReduceMin(labels); sel1=Less(Abs(labels−c1),0.5);
  suppress: labels += sel1·BIG (or Where); repeat. count_i = ReduceSum(sel_i). K small (e.g. 3) → cheap.
- Per-cell feature → per-component decision: out_val = Σ_i sel_i · f(count_i); split to channels via
  comparisons. This unlocks component-size recolor, unique-size detection, topology rules.

### B. ScatterND(reduction='add') histogram = O(1)-depth per-component aggregation [O12, O15, N27]
`hist = ScatterND(zeros[1000], Unsqueeze(Cast(labels,int64),[4]), weights, reduction='add')` then
`Gather(hist, labels_i64)` = per-cell "my component's total weight". Works for ANY number of
components (no K-loop). hist size 1000 so the BIG=999 sentinel lands in an unused bucket (no clamp).
Cost: hist tensor 4000 B + labels_i64 7200 B + gather output. **Requires opset 16** — see audit §3D.

### C. Per-cell degree / topology features via 4 Pad+Slice shifts [O15]
up/down/left/right presence; deg4, n_horiz, n_vert; endpoint = deg4==1; turn = n_horiz==1 ∧ n_vert==1;
straight-vs-bent path classification = component-sums of these. Generic kit for "shape topology" tasks.

### D. Boolean-reduction dtype narrowing [O17]
`Cast(bool→fp32) → ReduceSum → Greater(0)` ⇒ rewrite as `Cast(bool→uint8) → ReduceMax → Cast(u8→bool)`:
same node count, the big Cast intermediate drops 4× (9000 B → ... for (1,1,30,30): 3600→900 B).
Plus: ReduceSum-chain fusion (merge axes of consecutive ReduceSums, kills one intermediate) and
Cast-chain collapse (route past `Cast(fp16)→Cast(fp32)` pairs). These three gave +4.22 LB on a 5689
anchor; the 6029 bundle already has them absorbed (scanner finds 0 candidates there) — but OUR nets
may still have candidates. Scanner code lives in earlier Kaggle versions of Octavio's notebook.

### E. MaxPool's built-in padding replaces explicit Pad for min-propagation [O12 vs O9]
pads=[1,1,1,1] on MaxPool pads with -inf — exactly the right sentinel when operating on negated
labels. Saves one Pad node + one padded (1,1,32,32) intermediate per iteration (his v1 used
Pad+MaxPool; v2 dropped the Pads).

### F. Grader-faithful memory oracle [O6, O7]
cost = params (initializers + Constant values) + Σ over non-input/output tensors of
max(static_inferred_size, max ORT-profile runtime size) from one enable_profiling trace.
Claims exact match to the grader "to the hundredth" for self-built nets (3/3 submissions). Matches
our gate's model; confirms `output`-named final tensor excluded.

---

## 3. AUDIT INTEL (saves submission quota)

### A. Cross-bundle swapping cheap public nets = hidden-set massacre [O3]
v16 experiment: swapped 33 tasks in the 6029 bundle for 100× cheaper afr1ste-5689/konbu17 versions.
Predicted +116 LB; actual **−308 LB** (5720.77 vs predicted 6145.73). "Of the ~350 LB of original
score in the 33 swapped tasks, only ~42 LB retained — most cheaper-public-versions scored 0 on the
hidden private benchmark." Explicitly named tasks whose cheap public versions are hidden-set
overfits: **084, 153, 200, 285** (285 is in our target+WALL list). General rule: if the strong
bundle ships an EXPENSIVE solver where a cheap public one exists, the cheap one was already tested
and rejected. Never import cheap public nets for WALL tasks without isolated verification.

### B. Rewrites that introduce novel op types can score 0 despite local pass [O17]
"Or-tree restructure on **task158**" and "And-fusion across the bundle": both passed local
verification, both scored **0 LB**. Octavio's empirical rule: rewrites that REMOVE nodes or NARROW
dtypes within the graph's existing op vocabulary match the grader exactly; rewrites that INTRODUCE
new op chains (Or, And) into an existing trained net can zero out. (Likely grader-ORT behavioral
diff.) → For golf passes on existing nets, prefer node-removal/dtype-narrowing rewrites; avoid
injecting op types the net didn't already use. Task 158 is in our target list: treat as fragile.

### C. Hand-built TRUE-RULE solvers DO pass hidden [O3]
3/3 of his from-scratch builds (277, 330, 364) matched predicted LB within 0.01. Supports our
"principled constructions over fits" policy for WALL tasks.

### D. Opset discrepancy — TEST BEFORE RELYING (one quota submission)
Octavio's grader-ACCEPTED nets use **opset 14 (task277) and opset 17 (task330/364)** with
Where, float-Equal, And/Not, ConstantOfShape, and ScatterND(reduction='add'); he states "grader
accepts; bundle's task277 uses 17" [O12 comment]. Nano-engine's build_model also defaults opset 17
[N19]. This contradicts our README's "opset 10 only". If the grader really accepts opset 16+,
ScatterND-add histograms (§2B) + float Equal + Where become legal and several constructions get
cheaper. Worth ONE Kaggle test of a high-opset net before building on it; our local gate may
need a flag.

### E. Public-blend provenance warning [O0]
The 6154.71 "manual-only v205" bundle deliberately EXCLUDES "good-solution.zip, Anazemcev,
Massimiliano Ghiotto, Biohack44, and derived blend notebooks" — i.e. the author considers those
public blends contaminated with hidden-set overfits. Don't mine those sources for adoptable nets,
only for ideas.

### F. Ours vs his on the three hand-builds (no adoption value)
277: ours 14,617 vs his 120K; 330: ours 17,737 vs his 62K; 364: ours 76,538 vs his ~154K.
All three of ours cheaper — his value is rules + techniques, not bytes.

---

## 4. COMPANION DATASETS / REFS WORTH FETCHING

- `octaviograu/neurogolf-manual-rewrites-v205` (dataset): the 6154.71 submission.zip (400 ONNX)
  **plus `manual_rewrite_provenance.csv`** — a version→LB→change ladder of every manual rewrite.
  Highest-value fetch: per-task rewrite provenance at LB-verified scores.
- `jsrdcht/neurogolf-6029-submission-bundle` (dataset): the 6029 anchor bundle (397/400 tasks of
  his sub). Useful for diffing which tasks carry expensive deliberate solvers (= WALL signal).
- `octaviograu/neurogolf-2026-block-lb-drilling-5740-30` (notebook): "recursive block-LB drilling"
  protocol — binary-search LB ablations to attribute score per task block; established that pure
  public-bundle blending ceilings at 5740.30. Useful methodology for our isolated verification.
- Earlier versions of `octaviograu/6154-71-onnx-rewrites-hand-built-solvers` on Kaggle: contain the
  fusion-pattern scanner (ReduceSum-chain / Cast-chain / bool-narrowing) source.
- Nano-engine mounts (already known mostly): `afr1ste/neurogolf-5689-51-current-rules-open-solution`,
  `konbu17/neurogolf-2026-blend-source-v3-6-0`, `arcgen100k/the-arc-gen-100k-dataset`.

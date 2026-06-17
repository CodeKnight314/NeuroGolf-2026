# Mined: surgical precision-reduction + audit notebooks (2026-06-10)

Sources (tmp/kernel_src/):
- seddiktrk__surgical-onnx-precision-parameter-reduction (the original "surgical" kernel; base = kojimar 6275.09)
- biohack44__surgical-onnx-new-version-with-best-public (near-verbatim fork; base = biohack44/notebookd8205a6803 zip)
- kojimar__6275-09-lb-audited-neurogolf-onnx-overrides (pure zip-merge packaging kernel)
- wguesdon__6315-04-lb-neurogolf-audited-base-grafts (6315.04 LB; packaging + methodology writeup)

## 1. PER-TASK RECIPES
**None.** Zero construction/build scripts in any of the four — all are post-processing
(initializer surgery) or zip-merge kernels operating on shipped .onnx bundles. Task-specific
crumbs that ARE present:
- **task285** (target list): hardcoded as the worst offender in biohack44 cells 21 & 46 — the
  public-lineage task285 net had the MOST unused-initializer params AND the most safe-to-scalarize
  uniform tensors of all 400. If our best/task285 descends from a public bundle, run prune +
  dedup + scalarize on it; cheap points likely remain.
- **task233** (target list): hardcoded in biohack44 cell 33 as the task with the most duplicate
  initializers (identical (dtype,shape,bytes) under different names). Same action: dedup pass.
- **task158** (target list): see audit section — do NOT surgically touch.

## 2. NEW TECHNIQUES (vs our playbook)
Our playbook already has dedup + scalarize-uniform (build_final) and Constant-node→initializer.
Genuinely new/refined bits:

a) **SAFE_OPS whitelist for scalarizing uniform initializers** (seddiktrk cell 40/42): only
   scalarize if ALL consumers ∈ {Greater, Less, Equal, Add, Sub, Mul, Div, Where, Max, Min, And,
   Or, Not, Clip, LessOrEqual, GreaterOrEqual, Sum}; skip anything feeding shape-dependent ops
   (Conv, Pad, Reshape, Gather, MatMul, Concat, Tile, Expand...). They additionally gate on
   `onnx.shape_inference.infer_shapes(strict_mode=True)` and revert on failure (cell 48).
   **FOOTGUN even within SAFE_OPS:** if the uniform tensor was the LARGER broadcast operand
   (e.g. Add(zeros[1,1,30,1], x[1,1,1,30]) → [1,1,30,30]), scalarizing changes the output shape.
   This is the most plausible mechanism behind their task158 grader failure. Audit our own
   scalarizer for this case. Cost math: trivially small per tensor ([1,1,30,1]→scalar = −29
   params) — only matters in bulk or near a points-threshold.

b) **Chained-Add → variadic Sum** (wguesdon cell-0/1, "compaction rounds"): a chain of k−1 Adds
   summing k tensors creates k−2 interior intermediates; one Sum node with k inputs creates none.
   For full-grid fp32 that is **(k−2) × 36000 B saved** (fp16: ×18000). Sum is opset-10 legal and
   in their broadcast-safe set. We don't have this rewrite in golf_one — add it.

c) **Expand vs Tile selection** (wguesdon): they A/B the two materialization ops per site and
   keep the cheaper (differs in the aux initializer size: Tile takes a rank-length `repeats`
   int64 tensor, Expand a `shape` tensor; profiler-measured memory identical). Marginal but free.

d) **Differential-equivalence gate as the adoption criterion** (wguesdon): a rewrite ships only
   if it matches the incumbent on *thousands of random one-hot grids spread over the full 30×30
   field* with zero divergences, AND is strictly cheaper. Their stated theorem: "a graph that
   computes the identical function cannot fail the hidden set." **Strategic consequence for our
   WALL/target tasks (18,23,34,54,66,71,76,77,101,118,133,145,157,158,170,205,208,209,216,219,
   233,243,255,264,275,280,285,349,363,366,367,383,396...): structural rewrites of a
   Kaggle-VERIFIED net are risk-free and burn no quota; only NEW constructions need isolated
   verification.** Random one-hot full-field grids (not just benchmark examples) is a stronger
   equivalence check than our gate's example-based check — worth adding to golf_one for WALL tasks.

e) **Scorer quirk:** the official scorer renames every node to `node.output[0]` and parses the
   ORT profile by the substring "kernel_time" — seddiktrk cell 13 hard-fails any model whose
   tensor name contains `kernel_time`. Never name a tensor/output with that substring.

## 3. AUDIT INTEL (top priority)
- **task158 — explicit grader-incompatibility flag.** Both surgical kernels (seddiktrk cell 48,
  biohack44 cell 48): `SKIP_TASKS = {158}  # Known to fail on grader despite passing locally` —
  the uniform→scalar compression on task158 passes the full local check (train+test+arc-gen)
  but FAILS Kaggle. Independently, wguesdon cell-0: "**task158 repair** — a broken
  galaxy-surgical version corrected back to a clean solver." Conclusion: the galaxy2025 surgical
  lineage shipped a hidden-set-broken task158, and even the safe-looking scalarize pass breaks it.
  **Action: never apply initializer-scalarization to task158; if our best/task158 has galaxy/
  surgical ancestry, treat it as suspect and prefer the wguesdon "clean solver" version; spend a
  solo Kaggle probe only if cost differs materially.** (Note techniques.md says our 157 came from
  galaxy — 157 is fine per public record, 158 is the broken one.)
- **wguesdon 6315.04 bundle = whole-bundle hidden-verified.** Claim: "the bundle's LB equals the
  sum of its per-task scores with no silent failures" — i.e. all 400 nets in that submission are
  hidden-correct at their stated costs. Its companion `per_task_costs.csv` is therefore a
  **hidden-verified cost floor reference per task** — diff against work/costs.json: any target
  task where their cost < ours is a free, quota-safe graft (it is already Kaggle-proven inside
  6315.04).
- **LB-reconciliation audit method** (wguesdon cell-1): per-task points are exact and additive,
  so `LB_total == Σ max(1, 25 − ln(cost_t))` over hidden-correct tasks. If your observed LB falls
  short of the predicted sum, the deficit identifies how many points of tasks are silently wrong;
  bisect with **single-task solo probes** (submit with only one task swapped). Use this to verify
  our own bundles without per-task quota burn.
- **No other explicit overfit/fails-private task lists** appear in these four. kojimar's
  "audited" 6272/6275 titles imply per-task verification but the notebook is a bare zip merge —
  the audit evidence (which tasks were overridden) lives in its companion dataset, not the code.

## 4. COMPANION ARTIFACTS WORTH FETCHING
- **kojimar 6275.09 companion dataset** (attached to kernel `kojimar/6275-09-lb-audited-neurogolf-onnx-overrides`):
  `base_submission.zip` + `overrides.zip`. The overrides set = exactly the tasks kojimar's audit
  replaced on top of the public base → diffing it against base is itself audit intel (which public
  nets were distrusted). Dataset slug not in notebook metadata; find via the kernel's Data tab
  (`kaggle kernels output kojimar/6275-09-lb-audited-neurogolf-onnx-overrides` also yields submission.zip).
- **wguesdon 6315.04 companion dataset** (attached to `wguesdon/6315-04-lb-neurogolf-audited-base-grafts`):
  `submission.zip` (400 hidden-verified nets) + **`per_task_costs.csv`** (official cost+points,
  all 400 tasks). Highest-value fetch of the batch.
- biohack44 base bundle: kernel output of `biohack44/notebookd8205a6803`.
- Lineage refs (cited, lower priority): `octaviograu/6042-85-per-task-hand-built-onnx-solvers`,
  `jsrdcht/6029-09-lb-neurogolf-all-task-onnx-solution`, `kojimar/5800-55-lb-neurogolf-task-level-onnx-blend`.

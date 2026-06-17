# Mined: galaxy2025 artifact-v1, vyankteshdwivedi 6322.39, thbdh5765 6285.35 verified-merge
(miner session 2026-06-10; sources under tmp/kernel_src/)

## 0. TL;DR actionables
- **Fetch `thbdh5765/neurogolf-6285-35-probe-verified-bundle` NOW**: it contains probe-verified
  nets cheaper than our canon on three TARGET tasks — task255 cost 362,217 vs our 1,593,764
  (**+1.48 pts**), task101 223,843 vs 374,431 (**+0.49**), task133 191,453 vs 196,688 (+0.026).
  All three verified on the HIDDEN set by solo probe (see §3) → low WALL risk.
- galaxy2025's task157 gain is NOT a bespoke build — it's a generic 9-pass surgical optimizer
  (§2) over kojimar's 6272 bundle. Running the same passes over OUR best nets is the replication
  path; the passes we don't have are axis-broadcast init compression, ConstantOfShape→init→scalar
  folding, and bounded static-subgraph folding.
- **task158 audit warning** (target list): passes locally but FAILS the hidden grader after
  uniform-initializer→scalar compression (galaxy2025 hardcodes `SKIP_SCALAR_COMPRESSION={158}`,
  citing public notebook evidence). Never ship a scalar-compressed t158.

## 1. PER-TASK RECIPES
**None of the three sources contain explicit construction scripts for target tasks.**
- galaxy2025's `.py` is a transform pipeline (no per-task builds; only per-task special case is
  the t158 skip).
- Both notebooks are repack/merge kernels; the actual nets live in companion datasets.
- thbdh5765's 18 *hand-built* solvers cover target tasks **025, 101, 133, 191, 219, 243, 255, 382**
  (plus 009, 051, 092, 096, 129, 153, 161, 303, 324, 387), but the build scripts are not published —
  only the finished `.onnx` files in the bundle dataset. To learn their constructions, fetch the
  bundle and disassemble the graphs (esp. task255's 362k net — ours is 4.4× more expensive).
- vyanktesh cell `main-cell` STEP 2 comment gives exact costs of the three adoption wins
  (255: 362,217 / 101: 223,843 / 133: 191,453) — these are official-style static costs.

## 2. galaxy2025 `neurogolf-public-artifact-v1.py` — how the artifact is built
No generator, no training. Input = kojimar `neurogolf-6272-50-minimal-onnx-assets-v1`
(`base_submission.zip` + `overrides.zip`), merged, then per task: optimize → audit → revert if
not strictly better. Audit (`audit_one`, ~L149) = official `sanitize_model` + ORT session with
`ORT_DISABLE_ALL` + profiling, scored with official `calculate_memory`/`calculate_params`,
exactness on train+test+arc-gen. Pass order (`optimize_task`, ~L768):
1. prune unused initializers; 2. dedup identical initializers (canonical = shortest name);
3. uniform init → scalar (skipped for t158) — only if ALL consumers ∈ SAFE_BROADCAST_OPS
   = {Greater,Less,Equal,Add,Sub,Mul,Div,Where,Max,Min,And,Or,Not,Clip,Sum,(GE,LE)};
4. **axis-broadcast compression of initializers** (~L324): any axis along which the array is
   constant gets squeezed to 1, broadcasting restores it. NEW to us as a general pass.
   Cost math: (1,10,30,30) init constant over H,W → (1,10,1,1): 9000→10 params (−8990);
   row-only constancy (1,1,30,30)→(1,1,1,30): 900→30.
5. same compression applied to `Constant` NODE tensor attributes (~L384);
6. Identity elimination (rewire through, drop node);
7. dead-node elimination + re-prune inits;
8. Constant node → initializer conversion (kills the Constant's output-tensor MEMORY;
   we have this idea, theirs also re-dedups after);
9. **ConstantOfShape → initializer fold** (~L504): materialize the full tensor as an init.
   Math: CoS output (1,10,30,30) fp32 = 36,000 B memory → 9,000-param init (net −27,000);
   then pass 3 collapses it to **1 param** if consumers are broadcast-safe → net −36 kB/node.
10. **bounded static-subgraph folding** (~L703): fixed-point loop folding any node from
   {Add,Cast,ConstantOfShape,Equal,Expand,Greater,Less,Max,Min,Mul,Neg,Pad,Reshape} whose
   inputs are all initializers, IF the folded output ≤ 5000 elements (cap stops param blowup).
   Converts whole constant chains (each link = live memory) into one init, then prune+dedup.
   E.g. Expand→Cast→Mul chain of (1,10,30,30) fp32 = 3×36,000 B memory → ≤5,000 params.
Final hygiene worth copying: `del model.graph.value_info[:]` then strict shape-inference before
save (stale value_info can inflate/poison cost measurement); checker failure → byte-exact revert.
**task157 conclusion:** its +3.2 (≈e^3.2≈25× cost cut) came from these generic passes applied to
kojimar's t157 net — most plausibly passes 9+10+4 on huge constant tensors. Action: run passes
4/9/10 over our remaining fat nets (esp. trained-net survivors in the target-60).

## 3. thbdh5765 6285.35 "verified merge" — methodology + provenance
- **Solo-probe trick (saves quota-confidence, costs 1 sub/task):** submit a zip containing
  EXACTLY ONE task file; the LB readout is that task's hidden-set points. 19/19 of their probes
  matched the static cost-score prediction exactly.
- **Linearity audit (free):** `LB total == Σ per-task max(1, 25−ln(cost))` over hidden-correct
  tasks, EXACTLY. If a bundle's LB ≠ predicted sum, some net is silently hidden-wrong — bisect
  with solo probes. They predicted 6283.94 → scored 6283.94; 6285.35 → 6285.35. Use this to
  verify whole waves with ONE submission: predicted-vs-actual mismatch pinpoints overfits.
- Provenance: 380 tasks = kojimar audited 6275.09 (octaviograu v205 + jsrdcht 6029 lineage);
  18 hand-built (list in §1); 2 from rajathrpai (073, 099 — we already beat those: 910/4,910).
- **Audit intel:** "zero silent-fails in the audited [kojimar] base — that is NOT true of several
  older public blends" → treat pre-kojimar blends (raw jsrdcht 6029, older octaviograu merges,
  yasutakababa repacks) as containing hidden-set failures; only adopt from audited lineages
  (kojimar 6272/6275, wguesdon 6304, thbdh5765 bundle) without probing.
- Their hand-built set includes WALL tasks 096/101/133/219/243/255 — all probe-verified hidden-
  correct, so adopting from this bundle bypasses our WALL isolation concern for those nets.

## 4. vyankteshdwivedi 6322.39 — lineage + rewrites
- Build = `wguesdon/neurogolf-audited-base-6304` (6315.04 LB; itself octaviograu v205 + jsrdcht
  6029 + kojimar 6272/6275 + the galaxy/biohack/ghiotto/seddik fold wave) ⊕ thbdh5765 bundle
  (adopt where static cost strictly lower → the 255/101/133 wins) ⊕ two rewrites:
  - **P2 Cast-chain collapse:** Cast→Cast where the first Cast's output has a SINGLE consumer
    that is also Cast → delete the first Cast. Saves the intermediate tensor: (1,10,30,30)
    int64 = 72,000 B, fp32 = 36,000 B per deleted Cast. ⚠ Semantics-unsafe when the middle
    dtype truncates (float→int→float); they gate only on onnx.checker + static cost, NOT
    correctness re-eval. If we adopt this pass, add an exactness gate.
  - **P4 noop-Cast elimination:** Cast whose input elem_type == `to` attr (via shape inference
    typing) → remove. Pure win, saves output tensor bytes.
  - Their static cost estimator (= ours): Σ value_info elements×itemsize over fully-static
    shapes, skipping input/output/inits, + params incl. Constant-node attrs.
- ⚠ Discrepancy: notebook markdown claims 6322.69 LB; kernel slug/title says 6322.39 — a
  −0.30 delta consistent with one rewrite quietly losing points (or a version mismatch).
  Do not trust P2-rewritten nets from this kernel's output without a probe.

## 5. Kaggle refs worth fetching
- `thbdh5765/neurogolf-6285-35-probe-verified-bundle` (dataset) — submission.zip +
  `per_task_costs.csv` (official per-task cost+points for a verified 400-task bundle; great
  cross-check for our costs.json). **Highest priority** (task255/101/133 wins + 15 more
  hand-built nets to disassemble).
- `wguesdon/neurogolf-audited-base-6304` (dataset) — the 6315.04 base; per-task best-of audit.
- `kojimar/neurogolf-6272-50-minimal-onnx-assets-v1` (dataset) — base_submission.zip +
  overrides.zip; the audited-lineage root galaxy2025 transforms.
- galaxy2025 kernel OUTPUT — `static_node_fold_surgical_6272_v1_audit.csv`: per-task
  before/after cost, per-pass savings columns, and which tasks reverted (tells us exactly
  where passes 4/9/10 fire — a free map of which public nets still have foldable fat).

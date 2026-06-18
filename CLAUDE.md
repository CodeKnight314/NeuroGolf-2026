# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A competition entry for **NeuroGolf 2026** (IJCAI-ECAI championship, Kaggle): build the
*smallest* ONNX network that *byte-exactly* reproduces each of 400 ARC-AGI grid
transformations. The repo already holds a full 400/400 submission; the ongoing work is
**golfing solved tasks cheaper** — every fraction of a point comes from shrinking a net
that already passes.

Two things live here: the original **build pipeline** that produced the 400/400 baseline
(deterministic solvers + an agentic LLM harness), and the **golf grind loop** that is the
day-to-day activity now. Most sessions are the grind loop.

## Session handoff — 2026-06-17 (READ FIRST)

- **New team canonical merged.** The team dropped a fresh `canonical-submission/` (Kaggle-verified
  **6825.97**, ref submission "merged solution" 2026-06-17). It was merged into `submission/` and the
  dir deleted: per task, the cheaper of canon vs my locally-byte-exact frontier. Result = **canon 309
  nets + 91 of mine** (76 non-WALL + 15 WALL strict improvements). `submission.zip` rebuilt to match.
  Decisions cached at `/tmp/final_merge.json`; profiled true-costs of the 44 uint8 nets at `/tmp/prof44.json`.
- **Kaggle IS reachable this session** (despite the "local-only" memory note): `kaggle` CLI is authed
  (cached creds), competition slug `neurogolf-2026`. Submit with
  `kaggle competitions submit -c neurogolf-2026 -f submission.zip -m "<msg>"`; poll with
  `kaggle competitions submissions -c neurogolf-2026 --csv` (NB: `status` is a reserved zsh var — use
  another name in poll loops). A calibration submission of the merge was uploaded (msg mentions
  "canon 6825.97 baseline + 91 local-verified cheaper…"); **read its public score** to calibrate — if
  it lands below 6825.97, some of the 15 WALL substitutions are hidden-set-wrong and should be reverted
  to canon. If ≈6896, all 91 are hidden-correct.
- **Biggest takeaway:** the local scorer over-charges the team's uint8/empty-value_info nets — see the
  ⚠️ CRITICAL caveat in the scoring contract below. Trust Kaggle to calibrate before believing local
  totals on canon-style nets.
- This session also golfed **t255 65091→55840 (+0.1533)** via never-winning-template prune (margin-removal
  vein, tick44) — independent of the merge.

## The scoring contract (the whole game)

`lab/scorer.py` is a faithful port of the official grader and is the source of truth for
every cost number. Memorize:

- Each grid is one-hot encoded to a fixed **`(1, 10, 30, 30)` float32** tensor. A graph has
  exactly one input named `input` and one output named `output` of that shape.
- Output is thresholded **`> 0.0`** and must equal `one-hot(expected)` exactly (via
  `np.array_equal`) on **train + test + arc-gen** locally *and* on Kaggle's **hidden** set.
- **`points = max(1, 25 - ln(cost))`**, **`cost = params + memory`** where:
  - `params` = total element count of all initializers / `Constant` nodes.
  - `memory` = sum over every *named intermediate* tensor of `num_elements × dtype_itemsize`,
    at the **max of statically-inferred and profiler-observed shape**.
  - Tensors named `input` and `output` are **free** (excluded). A node writing directly to
    `output` costs 0 memory — always end the graph that way.
  - itemsizes: bool/uint8 = 1B, fp16 = 2B, fp32 = 4B, int64 = 8B per element.
- **⚠️ CRITICAL local-scorer caveat (found 2026-06-17 — see `memory/scorer-profiled-vs-static-divergence.md`):**
  `lab/scorer.py.calculate_memory` runs `onnx.shape_inference.infer_shapes(model, strict_mode=True)`
  and maxes that against the profiler trace. For a net that **declares tight value_info** (every net
  *you* build), strict-static == profiled, so the cost is exact (verified: runnable nets `static==eval`).
  But for nets that **ship empty/loose value_info AND have data-dependent shapes** (Min/Max/Slice/dynamic),
  strict re-inference massively **over-approximates** — the real grader effectively charges the
  *profiler-observed* runtime shape, which is far smaller. The team's canonical nets exploit this:
  e.g. t158 strict-static 158362 but profiled **11994**; t255 24747 vs **213**; t233 70086 vs **2715**.
  So `lab/scorer.py` (empty trace) **over-charged the 44 canonical uint8 nets by ~108 pts** — my
  static merge read 6788 when the true Kaggle score is **6825.97**. **Implication & untested lever:**
  value_info is NOT actually required (canon passes Kaggle with empty value_info); a data-dependent net
  whose tensors *run* smaller than strict inference suggests can be cheaper than the local scorer reports
  — probe loosening value_info on such a net. To measure true cost of an un-runnable net here, use the
  uint8→int32 shim + real profiler trace (`/tmp/prof_cost.py`).
- Because it's `ln(cost)`, a 50% cut is worth the same **+0.69** everywhere. **Small
  fixed-grid tasks crush hardest**: a 10×10 task's net pays mostly the 1800B Pad-to-30, so
  rebuilding a fat 24K fleet net at ~4–8K is routine and worth +1 to +1.6.
- The grader bans op **names**, not opset versions: no `Loop`/`Scan`/`NonZero`/`Unique`/
  `Compress`/`Sequence*`, statically-defined shapes on every tensor, file < 1.44 MB.
  **Opset 14 is probe-verified accepted** (float `Equal`/`GreaterOrEqual`/`CumSum`/
  `ScatterND` are legal). New scratch nets use **opset 14, ir_version 7**.

## Setup

```bash
pip install -r requirements.txt          # numpy, onnx, onnxruntime (torch optional)
# dataset already present in ./neurogolf-2026/ as task001.json … task400.json
```

All commands run from the repo root. Local env: onnxruntime 1.23.2 / onnx 1.21 / numpy 2.4,
macOS. **fp16 `Max`/`Min` (opset 12/13) is NOT implemented in this local ORT** — fine on
Kaggle but unverifiable here, so avoid it in new nets (see footguns).

## The golf grind loop (the daily workflow)

This is how a solved task gets golfed cheaper. The scheduler/gate/verify scripts are the
shared ledger; `canon/` is the Kaggle-verified ground truth.

### Working with the scheduler (how to pick what to grind)

`work/scheduler.py` is a slack-prioritized re-queue: it tells every agent which task has the
most points still on the table, so the fleet self-distributes instead of being assigned work.
A Claude agent should treat it as the single arbiter of *what to grind next* and as the
ledger that keeps agents off each other.

- **Pull a target, don't invent one.** Take the top of the queue and claim it atomically:
  ```bash
  python3 work/scheduler.py next --claim --who claude-derive   # claim the #1 task
  python3 work/scheduler.py next --k 10                        # browse the queue (no claim)
  python3 work/scheduler.py show <N>                           # one task's priority breakdown
  ```
  Use your own stable agent tag (e.g. `claude-derive`) everywhere so the ledger attributes
  passes to you.
- **How priority is computed** (so you can predict the queue):
  `priority = (slack + 0.05) · 0.5^dry · (1 + 1/(1+passes)) · cooldown`, where
  - `slack = min(3, max(0, ln(cur_cost / floor)))` — log-points above the estimated cost
    floor (25th-pct cost of similar/family-solved tasks). This is the real signal: distance
    above the floor predicts the next win, *not* absolute cost.
  - `0.5^dry` halves priority per **consecutive dry pass** (a pass that gained < 0.05 pts),
    so exhausted tasks sink. Any adoption resets `dry` to 0.
  - `cooldown = 0.15` for 6h after a pass **unless the cost moved since** (nothing new for
    the next agent to see) — so re-claiming a task you just touched is correctly deprioritized.
  Implication: the best targets are high-cost tasks far above their family floor with few
  prior passes — and small fixed-grid nets, which sit far above floor because they waste
  full-frame planes.
- **Always claim before building.** Claims are atomic (fcntl-locked) with a **2h TTL**;
  `next --claim` and `claim <N> --who …` both honor existing claims. `claim --steal` overrides
  a stale/foreign claim — only when you know the holder is dead.
- **Read the dossier before writing any ONNX** — it is the cumulative memory of every prior
  attempt and the single biggest waste-saver:
  ```bash
  python3 work/scheduler.py dossier <N>
  ```
  It surfaces: current cost + the existing net's construction trick, similar solved tasks'
  cheap recipes, the family's cheapest constructions, and the **attempt history** (passes,
  adoptions, shared `notes/taskNNN.md`, the last agent's handoff). Re-deriving a previous
  pass's dead end is the #1 way agents waste a pass.
- **Record EVERY pass — win or dry.** The queue is only as honest as its ledger; the
  `0.5^dry` decay only works if dry passes are logged. Adoptions auto-record through the gate,
  but a **failed/dry attempt is the one only you can log**:
  ```bash
  python3 work/scheduler.py record <N> --old <c> --new <c> --tag claude-derive   # a win
  python3 work/scheduler.py record <N> --dry --tag claude-derive                 # tried, nothing adopted
  ```
  Recording also releases your claim and re-queues the task at its new priority. A task is
  never "done": ~5 passes to optimum is normal and the median win per pass is small (~+0.2) —
  volume of honest re-passes is the engine.
- **Don't bother with refused tasks.** The scheduler skips `LOCAL_UNEVALUABLE` and walls; if
  the queue isn't offering something, that's usually why.

### The loop, step by step

1. **Claim** the highest-value target (or pick one by EV):
   ```bash
   python3 work/scheduler.py next --claim --who claude-derive   # top task by expected slack
   python3 work/scheduler.py dossier <N>                        # all known intel on task N
   python3 work/scheduler.py claim <N> --who claude-derive      # claim a specific task
   ```
2. **Verify the rule in numpy FIRST**, over *all* train+test+arc-gen, before any ONNX work.
   Re-deriving a dead end is the #1 waste; the dossier surfaces prior passes and notes.
   For a banked task, **dump the existing ONNX first** (op histogram → inits → node list →
   numpy replica) — it is hidden-set-exact ground truth.
3. **Build a cheaper net** as `scratch_taskNNN_<name>.py` at the repo root (see scaffold
   below); save the model to `/tmp/ng/`. The script self-verifies (numpy match count +
   `scorer.evaluate(..., run_examples=True)` printing cost/points/ready).
4. **Gate it** — atomic, only succeeds if byte-exact on the full benchmark AND strictly
   cheaper than the current best:
   ```bash
   python3 work/gate.py check <N> /tmp/ng/taskNNN_name.onnx          # read-only verdict
   python3 work/gate.py adopt <N> /tmp/ng/taskNNN_name.onnx --tag claude-derive
   ```
   ⚠️ `gate.py` parses **`--tag`**, not `--who` (passing `--who` silently logs tag `agent`).
5. **Persist**: copy the model to `solved_onnx/taskNNN.onnx`, write `work/notes/taskNNN.md`
   (the rule + architecture + hidden-set assumptions; injected into every future dossier),
   and append any reusable trick to `work/notes/findings.md`.
6. **Record + release** the pass in the ledger:
   ```bash
   python3 work/scheduler.py record <N> --old <oldcost> --new <newcost> --tag claude-derive
   python3 work/scheduler.py release <N>
   ```
7. **Bank** via a Kaggle verification round (advances the real submission). Run in the
   background and watch the log for the anchor line:
   ```bash
   nohup python3 work/run_verify_round.py --round rNN > tmp/rNN.log 2>&1 &
   # watch for: "round rNN: kept …" then "anchor score: <N>"
   ```
   `run_verify_round.py` snapshots pending `work/best` swaps, group-tests them on Kaggle,
   KEEPs (merges into `submission/` + `submission.zip`) or REVERTs each, then re-submits the
   merged baseline as the anchor to read the exact new verified score into
   `work/verified_base.json`.

### Canon sync (manual, after every banked round)

`canon/` is the durable record of the verified submission and is **not** updated by the
scripts — sync it by hand once the verify round process has fully exited (the zip finalizes
late; `while pgrep -f run_verify_round; do sleep 2; done` first):

- `canon/canon.json`: update `score`, `ref` (e.g. `"r64"`), `zip_md5`, and merge the new
  task entry into `tasks` (key by `t['task']`).
- `cp submission.zip canon/submission.zip`.
- Mirror `score`/`ref`/`zip_md5` into `work/verified_base.json`.
- Sanity check the carry files survived the merge before trusting the sync.

Then update the auto-memory (`MEMORY.md` index line + the state file) with the round result.

## The original build pipeline (how the 400/400 baseline was made)

Largely frozen, but this is how `submission/` was first assembled:

```bash
python scripts/solve_all.py            # run deterministic solvers (src/solvers.py) → solved_specs/
python scripts/build_final.py          # re-validate everything → submission/, submission.zip, scoreboard.csv
python scripts/build_final.py --optimize   # also try fp16/cse/static-crop variants
python scripts/synth_check.py <N> <spec.json>   # score one hand-built spec against task N
python lab/app.py                      # visual graph builder + byte-exact validator → :8000
python harness/run.py --tasks 1-400 --models … --concurrency 4   # agentic harness (needs .env key)
```

Token-free golf helpers that auto-gate + auto-record (useful when not hand-building):
`python3 work/golf_one.py <N> --seconds 90` (fp16/cse/crop/rewrite search) and
`python3 work/enum_dag.py <N> --seconds 120` (beam search over an opset-14 op alphabet).

## Repository layout

- `neurogolf-2026/taskNNN.json` — the benchmark per task: `train`/`test`/`arc-gen` examples.
- `lab/scorer.py` — **the cost/correctness oracle**; `lab/app.py` GUI; `lab/compiler.py` spec→ONNX.
- `work/` — the shared grind workspace:
  - `scheduler.py` (slack-priority queue + pass ledger `passes.json`), `gate.py` (atomic
    byte-exact + cheaper gate → `work/best/`, frontier in `costs.json`, `gate_log.csv`),
    `run_verify_round.py` (Kaggle banking), `verified_base.json`.
  - `notes/taskNNN.md` (per-task intel), `notes/findings.md` + `notes/techniques.md` +
    `harness/playbook.md` (the technique bibles — **read before building**).
  - `best/` = current cheapest gated nets; `adopted/`/`rejected/` = candidate history.
- `canon/` — Kaggle-verified ground truth (`canon.json` + `submission.zip`); synced by hand.
- `submission/` + `submission.zip` — the live verified build (advanced only by verify rounds).
- `solved_onnx/taskNNN.onnx` — persisted final nets; `solved_specs/` — JSON graph specs.
- `scratch_taskNNN_*.py` — hand-built golf builders at repo root (one per attempt/variant).
- `src/` — solvers, optimizer, Kaggle verify loop; `scripts/` — pipeline drivers.
- `task_classification.csv` / `scoreboard.csv` — task families / live per-task scores.

## The scratch builder scaffold

Every hand-built net follows the same shape (see `scratch_task051_arrowray.py`,
`scratch_task156_sizefill.py` as templates):

- Helpers `ini(arr, dtype, name)` appends an initializer; `n(op, ins, shape, tp, out, **attrs)`
  appends a node + matching `value_info` (skips declaring `"output"`). Build the graph as
  `(1,10,30,30)` f32 `input` → bool `output`, opset 14, ir_version 7.
- **V1-domain value plane** (the workhorse for fixed-grid tasks): `Conv(input, arange 1..10)`
  via an `Einsum` with `eye(N,30)` crops gives a single `(1,1,N,N)` plane where each cell
  holds its color value, out-of-grid = 0. Do all logic on that small N×N plane, then `Pad`
  back to 30×30 and `Equal` against `arange(1,11)` reshaped to `(1,10,1,1)` to re-one-hot
  into `output`. Working at the true grid size N instead of 30 is most of the savings.
- `main()` runs onnxruntime over every example for an exact count, then
  `scorer.evaluate(model, task, run_examples=True)` for cost/points/ready.

## Hard constraints & footguns

- **Locally unevaluable — TWO distinct kernel gaps in local ORT 1.23.2** (don't conflate them):
  - **fp16 `Max`/`Min`**: tasks **74, 96, 115, 117, 146, 286, 287, 325** (the gate refuses these).
    Avoid fp16 `Max`/`Min` in *any* new net or you can't verify it locally.
  - **uint8 `Min`/`Max`** (and int8): NOT implemented at any opset locally. The team's canonical
    submission uses these heavily — ~40 canon nets fail to *load* with `NOT_IMPLEMENTED` here. They
    are NOT fp16 and NOT broken; they're fine on Kaggle. **Verify them locally with a value-preserving
    uint8→int32 shim** (Cast inputs to int32 around each `Min`/`Max`, run, Cast output back) — doesn't
    change the submitted net's bytes/cost. All 44 such canon nets confirmed byte-exact this way 2026-06-17.
- **WALL tasks** (overfit traps — cheaper local fit is often hidden-set-wrong; get isolated
  Kaggle verification): 18,23,34,44,46,54,66,71,74,76,77,80,86,90,96,101,118,133,145,157,158,
  170,205,208,209,216,219,233,243,255,264,265,271,275,277,280,285,286,319,349,361,363,366,367,
  383,392,396. Prefer principled constructions over fits here.
- Tasks 66, 206, 209 error on the all-zero dummy input but evaluate fine on real examples
  (gate handles it).
- **ORT / opset-14 gotchas** (each cost a debug round at least once):
  - No bool `Where` kernel — select between bool branches with fp16 arithmetic
    (`hl*a + (1-hl)*b`), not `Where`.
  - `ReduceMax`/`ArgMax` take **axes as an attribute**; `ReduceSum` takes axes as an **input**.
  - V1-domain plane: empty in-grid cells have value **1**, not 0 — shape tests need `> 1.5`,
    not `> 0.5`.
  - 0-d `Gather` index constants drop a rank → use 1-D `[i]`. fp16 scalar consts must be 0-d
    `np.float16(x)`. `ReduceSum keepdims=0` of a `(10,)` gives shape `()` not `(1,)` — declare
    it correctly or the scorer's shape-merge warns/breaks.
- The `submission.zip` advances **only** through a verify-round anchor; never hand-edit it.
  `canon/` sync is manual and must wait for `run_verify_round` to fully exit (late zip finalize).
- `git` is initialized but commit/push only when explicitly asked. The dataset and `tmp/` are
  large; `tmp/`, `__pycache__/`, `*.pyc`, `.DS_Store` are gitignored.

## Cost cheat-sheet

| construct | cost |
|---|---|
| `(1,10,30,30)` fp32 intermediate | 36 000 B |
| same in fp16 | 18 000 B |
| same as bool/uint8 (`Greater` output) | 9 000 B |
| K×K cropped fp32 (K=10) | 4 000 B |
| Pad a 10×10 plane back to 30×30 (fp16) | 1 800 B |
| 10×10×1×1 Conv weights | 100 params |
| final node → `output` | 0 memory |

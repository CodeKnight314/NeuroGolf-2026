# work/ — shared subagent workspace (NeuroGolf 2026)

Goal: push the Kaggle public score above the current verified **6352.91** (canon)
by making per-task ONNX nets CHEAPER while staying byte-exact.

## Score rules (memorize)
- `points(task) = max(1, 25 - ln(cost))`, `cost = params + intermediate-tensor bytes`.
- Output thresholded `> 0`; must equal one-hot expected EXACTLY on train+test+arc-gen
  (the gate enforces all of it) AND on Kaggle's hidden sets.
- Opset version is NOT checked — the validator bans op NAMES + custom domains only.
  Opset 14 is probe-verified accepted by the real grader (2026-06-10): float-Equal,
  GreaterOrEqual, CumSum, ScatterND are all legal. Probe (1 submission) before relying
  on any OTHER exotic op. Single input/output (1,10,30,30) float32, no Loop/Scan/
  NonZero/Unique/Compress/Sequence ops, statically-defined shapes on every tensor,
  file < 1.44 MB. A node writing directly to `output` costs 0 memory.

## Protocol
1. READ FIRST: `work/notes/techniques.md`, then `harness/playbook.md` (deep technique bible).
2. PICK YOUR TARGET — do NOT golf an arbitrary or assigned task. The scheduler ranks
   every solved task by EXPECTED FRACTIONAL SLACK (points = 25 − ln(cost), so distance
   above the peer-cost floor predicts the next win — not absolute cost), decayed by
   consecutive dry passes:
   - claim the top task (atomic, 2h TTL, keeps agents off each other):
       `python3 work/scheduler.py next --claim --who <yourtag>`
   - browse the queue / one task's breakdown:
       `python3 work/scheduler.py next --k 10`  |  `python3 work/scheduler.py show <N>`
3. GET THE DOSSIER — one command surfaces everything known about your task:
       `python3 work/scheduler.py dossier <N>`
   (current cost + rule, the current solution's construction trick, similar solved
   tasks' cheap constructions, the family's cheapest recipes, and ATTEMPT HISTORY:
   prior passes/lanes, adoptions, shared notes, the last agent's handoff). Read it
   BEFORE building — re-deriving a previous pass's dead end is the #1 waste.
   Raw artifacts: best net `work/best/taskNNN.onnx`, live costs `work/costs.json`,
   spec (if any) `solved_specs/taskNNN.json`, benchmark `neurogolf-2026/taskNNN.json`.
4. Build a candidate (spec via `lab/compiler.py`, or raw `onnx.helper`), then:
   - quick verdict:  `python3 work/gate.py check <N> <file.onnx>`
   - submit:         `python3 work/gate.py adopt <N> <file.onnx> --tag <yourtag>`
   Adoption is atomic and only succeeds if exact AND strictly cheaper. NEVER write
   to work/best/ directly.
5. RECORD EVERY ATTEMPT, win or dry — the queue is only as honest as its ledger.
   Adoptions auto-record via the gate; a failed attempt is the one ONLY YOU can log:
       `python3 work/scheduler.py record <N> --dry --tag <yourtag>`
   Recording releases your claim and re-queues the task at its new priority.
   A task is never "done": ~5 passes to optimum is the norm (44th-place writeup),
   median win per pass is small (+0.2) — volume of re-passes is the engine.
6. SHARE: append discoveries to `work/notes/taskNNN.md` (task-specific) and
   `work/notes/findings.md` (generalizable tricks, one bullet each). Task notes are
   injected into every future pass's dossier — a dead end written down once is
   never re-derived; an unwritten one costs every later agent a pass.
7. Token-free golf of an existing net: `python3 work/golf_one.py <N> --seconds 90`
   (runs fp16/cse/crop/rewrite search + auto-adopts + auto-records the pass).
8. Token-free ENUMERATION of a structurally NEW net (don't just shrink the old one):
   `python3 work/enum_dag.py <N> --seconds 120`  |  `--sweep K` (top-K from scheduler)
   Beam-search over an opset-14 op alphabet (flips/shifts/crops/tiles/fractals/cumsum/
   smears/neighbor-counts + a least-squares color-mix finisher, CEGIS probe refinement),
   verified exactly on every local example, then gated + recorded automatically.

## Hard constraints / footguns
- Tasks 74, 96, 115, 117, 146, 286, 287, 325: local onnxruntime CANNOT run them
  (fp16 Max/Min op gap). DO NOT touch — gate refuses them.
- Avoid Min/Max ops on float16 tensors in NEW nets (same local ORT gap → unverifiable).
- Tasks 66, 206, 209 fail inference on the all-zero dummy input but evaluate fine on real
  examples; gate handles them — just don't be surprised by warnings.
- WALL tasks (overfit traps; cheaper often = hidden-set-wrong): 18,23,34,44,46,54,66,71,74,
  76,77,80,86,90,96,101,118,133,145,157,158,170,205,208,209,216,219,233,243,255,264,265,271,
  275,277,280,285,286,319,349,361,363,366,367,383,392,396. Local adoption is allowed but
  these get ISOLATED Kaggle verification later; prefer principled constructions over fits.
- At opset 10 semantics: `Clip` is float-only, no GreaterOrEqual (use Not(Less)),
  Equal needs int inputs, Slice takes int64 INPUTS, Pad/Reduce*/ArgMax use attributes.
  Declaring opset 14 LIFTS the first three (GreaterOrEqual + float-Equal legal,
  probe-verified) — but check local onnxruntime runs your construction (gate does this).
  ArgMax returns FIRST max at every opset.

## Cost cheat-sheet
| construct | cost |
|---|---|
| (1,10,30,30) fp32 intermediate | 36 000 B (~-0.7 pts each at 100k) |
| same in fp16 | 18 000 B |
| same as bool/u8 (Greater output) | 9 000 B |
| K×K cropped fp32 (K=10) | 4 000 B |
| 10×10×1×1 Conv weights | 100 params |
| final node → `output` | 0 memory |

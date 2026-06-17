<p align="center">
  <img src="docs/logo-bw-wide.png" alt="NeuroGolf" width="720">
</p>

# NeuroGolf 2026 — ARC-AGI ONNX golfing

Build the **smallest possible** ONNX networks that exactly reproduce each
[ARC-AGI](https://arcprize.org/) transformation. Every solved task ships one
`taskNNN.onnx`; a solution scores points only if it is **byte-exact correct**
and earns *more* points the *cheaper* the network is. Entry for the
**IJCAI-ECAI 2026 NeuroGolf Championship** on
[Kaggle](https://www.kaggle.com/competitions/neurogolf-2026).

This repository contains my competition solution — a full **400/400** submission
assembled from deterministic solvers and an agentic LLM harness (primarily
**DeepSeek V4 Pro** and **MiniMax M3**). The Kaggle-confirmed build in `canon/`
scored **6352.91** on the public leaderboard (`canon/canon.json`).

## The game in one paragraph

Each grid is one-hot encoded to a fixed `(1, 10, 30, 30)` float32 tensor. A
submitted graph has exactly one `input` and one `output` of that shape; the
output is thresholded at `> 0` and must equal the expected one-hot array
exactly, on the public **and** a hidden private set. Score per solved task is
`max(1, 25 - ln(cost))` where `cost = (total params) + (intermediate-tensor
memory in bytes)`. So a zero-param passthrough scores the full 25, and every
extra full-grid intermediate tensor (`9000 × 4 = 36 KB`) costs ~6 points. The
whole craft is collapsing a transform into as few cheap ops as possible.

| cost | points | example |
|------|--------|---------|
| 0    | 25.0   | pure passthrough / no params |
| 100  | 20.4   | one 10×10×1×1 Conv (color remap) |
| 900  | 18.2   | one 10×10×3×3 Conv |
| 36k  | 14.5   | one extra full-grid intermediate tensor |

## How solutions are produced

Two sources write into `solved_specs/` (graph specs) and `solved_onnx/`
(raw nets). One assembler re-validates everything and zips the passing nets:

1. **Deterministic solvers** (`src/solvers.py`, driven by `scripts/solve_all.py`) —
   pure `task -> spec` functions for common transform families (identity,
   transpose, crop, color map, conv1/conv3, tile, upscale, fractal, …).
2. **Agentic harness** (`harness/`) — LLM agents compose opset-10 graphs
   tool-by-tool against the same byte-exact verifier.

Everything is gated by `lab/scorer.py` (a faithful port of the official scorer):
a net is kept only if it is exactly correct on the full benchmark, so **model
quality affects coverage, never correctness**.

### Agent tooling

Beyond the standard agentic harness, the harness adds:

- **Verify-first gates** — `check_rule` tests a numpy `transform(grid)` over all
  train+test+arc-gen before any ONNX work; `quick_test` sketches on a few
  representative examples for faster iteration.
- **Reuse & golf helpers** — `similar_solutions` surfaces nearest already-solved
  tasks with build scripts; `cost_breakdown` attributes params/memory per node.
- **Compounding playbook** — `harness/playbook.md` is injected into every run;
  solved agents can append one verified technique via `add_technique`.
- **Anti-spiral steering** — reasoning interrupts, loop nudges, model
  escalation with synthesis handoffs (`handoff.md`), and an optional `--vision`
  path that renders grids as images.
- **Live monitor** — `harness/monitor.py` polls per-task `status.json` for a
  curses dashboard during long runs.
- **Golf** — `scripts/golf_search.py` and `src/optimize.py` run scorer-gated,
  equivalence-preserving rewrites (CSE, constant folding, fp16, static crop).

`scripts/build_final.py` is the canonical assembler: it re-validates every
artifact against the full benchmark and writes `submission/`, `submission.zip`,
and `scoreboard.csv`.

## Setup

```bash
pip install -r requirements.txt          # numpy, onnx, onnxruntime, flask, httpx; torch optional

cp .env.example .env                      # then add your OPENROUTER_API_KEY / MINIMAX_KEY (harness only)

# Download the competition dataset into ./neurogolf-2026/
#   https://www.kaggle.com/competitions/neurogolf-2026
kaggle competitions download -c neurogolf-2026 -p neurogolf-2026 && \
  (cd neurogolf-2026 && unzip -o '*.zip')
```

All commands are run from the repo root.

## Quickstart

```bash
# Run all deterministic solvers over the 400 tasks -> solved_specs/
python scripts/solve_all.py

# Assemble & validate the submission -> submission/, submission.zip, scoreboard.csv
python scripts/build_final.py
python scripts/build_final.py --optimize    # slower: also try fp16/cse/static-crop variants

# Score/debug one hand-built spec against a task's full benchmark
python scripts/synth_check.py <task_num> <spec.json>

# Golf one solved net cheaper (token-free, scorer-gated, dry run)
python scripts/golf_search.py <task_num> --seconds 60

# Flag which solved tasks are hidden-set generalization risks
python scripts/audit_generalization.py

# Visual graph builder + byte-exact validator
python lab/app.py                            # -> http://localhost:8000

# Agentic harness (needs API key in .env)
python harness/run.py --tasks 1-400 --models deepseek/deepseek-v4-pro --concurrency 4
python harness/monitor.py                    # live dashboard
python harness/selftest.py                   # offline smoke test (no API key)
```
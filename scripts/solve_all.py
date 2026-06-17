"""Run all Tier-1 solvers over the 400 tasks, keep the best verified solution
per task, and write graph specs to solved_specs/.

Correctness/cost go through lab/scorer.py (byte-exact with the official
validator); a graph is only ever kept if it passes the FULL benchmark
(train+test+arc-gen), which is our proxy for the hidden private set.

Run:  python3 scripts/solve_all.py
Then: python3 scripts/build_final.py   # submission.zip, scoreboard.csv, lab /dashboard

Out:  solved_specs/taskNNN.json
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import onnxruntime

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab"):
    _d = str(ROOT / _p)
    if _d not in sys.path:
        sys.path.insert(0, _d)
import compiler  # noqa: E402
import scorer    # noqa: E402
import solvers   # noqa: E402

TASK_DIR = ROOT / "neurogolf-2026"
SPEC_DIR = ROOT / "solved_specs"


def load_task(n):
    with open(TASK_DIR / f"task{n:03d}.json") as f:
        return json.load(f)


def quick_ok(model, task):
    """Fast filter: exact match on train+test only, plain (unprofiled) session."""
    try:
        sess = onnxruntime.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"])
    except Exception:
        return False
    for ex in task.get("train", []) + task.get("test", []):
        b = scorer.convert_to_numpy(ex)
        if b is None:
            continue
        try:
            out = (sess.run(["output"], {"input": b["input"]})[0] > 0.0).astype(np.float32)
        except Exception:
            return False
        if not np.array_equal(out, b["output"]):
            return False
    return True


def solve_task(n):
    task = load_task(n)
    best = None
    for name, fn in solvers.SOLVERS:
        try:
            spec = fn(task)
        except Exception:
            spec = None
        if spec is None:
            continue
        try:
            model = compiler.compile_graph(spec)
        except Exception:
            continue
        if not quick_ok(model, task):
            continue
        # Survivor: confirm on full arc-gen + measure exact cost.
        res = scorer.evaluate(model, task, run_examples=True)
        if not res.get("ready"):
            continue
        cand = {"name": name, "spec": spec, "model": model,
                "cost": res["cost"], "points": res["points"],
                "params": res["params"], "memory": res["memory"]}
        if best is None or cand["cost"] < best["cost"]:
            best = cand
    return best


def main():
    SPEC_DIR.mkdir(exist_ok=True)
    task_nums = sorted(int(p.stem.replace("task", ""))
                       for p in TASK_DIR.glob("task*.json"))

    by_solver = {}
    solved = 0
    total_points = 0.0
    for i, n in enumerate(task_nums, 1):
        best = solve_task(n)
        if best:
            solved += 1
            total_points += best["points"]
            by_solver[best["name"]] = by_solver.get(best["name"], 0) + 1
            spec = dict(best["spec"])
            spec["task"] = n
            with open(SPEC_DIR / f"task{n:03d}.json", "w") as f:
                json.dump(spec, f)
        if i % 25 == 0 or i == len(task_nums):
            print(f"  [{i:3d}/{len(task_nums)}] solved={solved} "
                  f"points={total_points:.0f}", flush=True)

    print("\n==================== SUMMARY ====================")
    print(f"  solved        : {solved}/400")
    print(f"  total points  : {total_points:.1f}")
    print(f"  avg pts/solved: {total_points/solved:.2f}" if solved else "  (none)")
    print(f"  vs target 6300: {total_points - 6300:+.0f}")
    print("  by solver     :", dict(sorted(by_solver.items(), key=lambda kv: -kv[1])))
    print(f"  wrote {SPEC_DIR.name}/ — run build_final.py for submission.zip + scoreboard")


if __name__ == "__main__":
    main()
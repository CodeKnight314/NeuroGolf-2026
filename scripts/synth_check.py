"""Helper for the agent-synthesis loop: compile a graph spec, score it
byte-exactly against a task's FULL benchmark, and (on failure) show one failing
example decoded so the agent can debug.

Usage:
    python3 scripts/synth_check.py <task_num> <spec.json>

Prints a JSON line:
    {"ready": bool, "cost", "points", "params", "memory",
     "arc_agi": {...}, "arc_gen": {...}, "error",
     "fail_example": {"input","expected","predicted"}  # only when not ready
    }
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab"):
    _d = str(ROOT / _p)
    if _d not in sys.path:
        sys.path.insert(0, _d)
import compiler  # noqa: E402
import scorer    # noqa: E402

TASK_DIR = ROOT / "neurogolf-2026"


def main():
    if len(sys.argv) != 3:
        print(json.dumps({"ok": False, "error": "usage: scripts/synth_check.py <task_num> <spec.json>"}))
        return
    n = int(sys.argv[1])
    spec = json.load(open(sys.argv[2]))
    task = json.load(open(TASK_DIR / f"task{n:03d}.json"))
    try:
        model = compiler.compile_graph(spec)
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"ready": False, "stage": "compile", "error": str(e)}))
        return
    res = scorer.evaluate(model, task, run_examples=True)
    out = {
        "ready": bool(res.get("ready")),
        "cost": res.get("cost"), "points": res.get("points"),
        "params": res.get("params"), "memory": res.get("memory"),
        "arc_agi": res.get("arc_agi"), "arc_gen": res.get("arc_gen"),
        "error": res.get("error"),
    }
    ff = res.get("first_failure")
    if ff and not res.get("ready"):
        try:
            out["fail_example"] = {
                "input": ff["input"], "expected": ff["output"],
                "predicted": scorer.run_single(model, ff["input"]),
            }
        except Exception as e:  # noqa: BLE001
            out["fail_example_error"] = str(e)
    print(json.dumps(out))


if __name__ == "__main__":
    main()

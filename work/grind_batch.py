#!/usr/bin/env python3
"""Batch grind helper: for a list of tasks (or top-K of a family from the scheduler),
run demote_v2, gate-check, and report a per-task verdict so a tick can process many
tasks at once instead of one-per-turn. Does NOT auto-adopt (the agent inspects wins
and adopts the real ones) but prints the exact adopt/record commands.

Usage:
  python3 work/grind_batch.py --family focus --k 10      # top-K focus tasks not yet claimed
  python3 work/grind_batch.py 184 189 47 131             # explicit task list
"""
import argparse
import json
import subprocess
import sys

ROOT = "/Users/richardtang/Desktop/Projects/NeuroGolf-2026-main"
CARRY = {1, 400}  # protected canon carries — never grind


def costs():
    return json.load(open(f"{ROOT}/work/costs.json"))


def demote(task, old):
    r = subprocess.run([sys.executable, "demote_v2.py", str(task), str(old)],
                       cwd=ROOT, capture_output=True, text=True, timeout=300)
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    return tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", type=int, nargs="*")
    ap.add_argument("--family", default=None)
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()

    c = costs()
    if a.tasks:
        tasks = a.tasks
    else:
        out = subprocess.run(
            [sys.executable, "work/scheduler.py", "next", "--family",
             a.family or "focus", "--k", str(a.k + 5), "--json"],
            cwd=ROOT, capture_output=True, text=True).stdout
        rows = json.loads(out)
        tasks = [r["task"] for r in rows][:a.k]

    print(f"batch: {tasks}\n")
    wins, dries = [], []
    for t in tasks:
        if t in CARRY:
            print(f"t{t}: SKIP (protected carry)")
            continue
        old = c.get(str(t), {}).get("cost")
        if not old:
            print(f"t{t}: no cost on record, skip")
            continue
        old = int(old)
        line = demote(t, old)
        is_win = "gain +" in line and "+-" not in line and "+0.000" not in line
        tag = "WIN " if is_win else "dry "
        print(f"t{t} (old {old}): {tag}{line}")
        (wins if is_win else dries).append(t)

    print(f"\n=== {len(wins)} demote win(s): {wins} ===")
    for t in wins:
        print(f"  python3 work/gate.py adopt {t} /tmp/ng/task{t:03d}_v2.onnx --tag claude-derive")
    print(f"=== {len(dries)} dry (need structural look or floored): {dries} ===")


if __name__ == "__main__":
    main()

"""Rebuild scoreboard.csv from submission/ nets (cost-only; ready=True trusted from Kaggle).

Usage: python scripts/rebuild_scoreboard.py [--full]   (--full also runs examples)
"""
import sys, os, csv, json, pathlib, multiprocessing as mp

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab"):
    d = str(ROOT / _p)
    if d not in sys.path:
        sys.path.insert(0, d)


def eval_one(args):
    n, full = args
    import onnx
    import scorer
    p = ROOT / "submission" / f"task{n:03d}.onnx"
    if not p.exists():
        return (n, None, None, False, "missing")
    task = json.load(open(ROOT / "neurogolf-2026" / f"task{n:03d}.json"))
    try:
        m = onnx.load(str(p))
        r = scorer.evaluate(m, task, run_examples=full)
        ready = r.get("ready") if full else True
        return (n, r.get("cost"), r.get("points"), ready, r.get("error") or "")
    except Exception as e:  # noqa: BLE001
        return (n, None, None, False, str(e))


def main():
    full = "--full" in sys.argv
    with mp.Pool(8) as pool:
        rows = pool.map(eval_one, [(n, full) for n in range(1, 401)])
    rows.sort()
    out = ROOT / "scoreboard.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "cost", "points", "ready", "error"])
        for n, cost, pts, ready, err in rows:
            w.writerow([n, cost if cost is not None else "", f"{pts:.4f}" if pts else "", ready, err])
    total = sum(p for _, _, p, r, _ in rows if p and r)
    print(f"wrote {out}; sum points (ready) = {total:.2f}; missing/err = "
          f"{[n for n, c, _, _, _ in rows if c is None]}")


if __name__ == "__main__":
    main()

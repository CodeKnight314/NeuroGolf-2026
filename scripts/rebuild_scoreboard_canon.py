"""Rebuild scoreboard.csv (verified-baseline bookkeeping) from submission/.

submission/ must hold the Kaggle-verified nets. Writes the 5-column schema
run_verify_round.write_scoreboard uses: task,cost,points,ready,error.
The 8 LOCAL_UNEVALUABLE tasks get ready=True with empty cost/points
(Kaggle-trusted, historical convention).
"""
import csv
import json
import multiprocessing as mp
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
UNEVAL = {74, 96, 115, 117, 146, 286, 287, 325}


def eval_one(n):
    sys.path.insert(0, str(ROOT / "lab"))
    import onnx
    import scorer
    p = ROOT / "submission" / f"task{n:03d}.onnx"
    task = json.load(open(ROOT / "neurogolf-2026" / f"task{n:03d}.json"))
    try:
        m = onnx.load(str(p))
        r = scorer.evaluate(m, task, run_examples=True)
        return (n, r["cost"], r["points"], r["ready"], r.get("error") or "")
    except Exception as e:  # noqa: BLE001
        return (n, None, None, False, str(e)[:80])


def main():
    with mp.Pool(8) as pool:
        rows = pool.map(eval_one, range(1, 401))
    rows.sort()
    bad = []
    with open(ROOT / "scoreboard.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "cost", "points", "ready", "error"])
        for (n, cost, pts, ready, err) in rows:
            if n in UNEVAL:
                w.writerow([n, "", "", True, ""])
                continue
            if not ready:
                bad.append((n, err))
            w.writerow([n, cost, pts, ready, err])
    total = sum(r[2] for r in rows if r[0] not in UNEVAL and r[2])
    print("rebuilt scoreboard: 400 rows")
    print("not-ready (excl 8 uneval):", bad[:10])
    print(f"sum of local points (392 evaluable): {total:.2f}")


if __name__ == "__main__":
    main()

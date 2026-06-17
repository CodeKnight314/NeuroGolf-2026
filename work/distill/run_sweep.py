"""Sweep architectures over a few tasks; log results to JSONL. Background-friendly."""
import sys, json, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import distill_core as D

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "work" / "distill" / "sweep_results.jsonl"

# (task, current_cost) — 122/099 are KNOWN single-conv (validation: can we hit exact?),
# 173/054/133 are expensive conv-heavy targets (can we beat current cost?).
TARGETS = [(122, 2510), (99, 3510), (173, 175243), (54, 150548), (133, 191455)]
ARCHS = [(1, 10, 3), (1, 10, 5), (2, 16, 3), (3, 24, 3), (3, 32, 5), (4, 32, 3)]

fout = open(OUT, "w")
for task, cur in TARGETS:
    best = None
    for (L, Hd, K) in ARCHS:
        t0 = time.time()
        try:
            r = D.distill(task, layers=L, hidden=Hd, kernel=K, epochs=1200, lr=0.02,
                          l1=1e-4, margin=0.5, current_cost=cur, verbose=False,
                          train_subset=48, max_seconds=40)
        except Exception as e:  # noqa: BLE001
            r = {"task": task, "layers": L, "kernel": K, "error": str(e)[:120], "ready": False}
        r["secs"] = round(time.time() - t0, 1)
        fout.write(json.dumps(r) + "\n"); fout.flush()
        tag = ""
        if r.get("ready"):
            tag = f"EXACT cost={r['cost']} beats={r.get('beats_current')}"
            if best is None or r["cost"] < best["cost"]:
                best = r
        else:
            tag = f"frac={r.get('train_exact_frac')}"
        print(f"task{task:03d} L{L} h{Hd} k{K}: {tag} ({r['secs']}s)", flush=True)
    print(f"==> task{task:03d} BEST: "
          + (f"cost {best['cost']} vs {cur} (beats={best.get('beats_current')})" if best
             else "no exact arch found"), flush=True)
fout.close()
print("SWEEP DONE")

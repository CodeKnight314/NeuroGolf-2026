"""Shared candidate gate for NeuroGolf subagents.

The ONLY way a net enters work/best/. Full byte-exact validation (train+test+arc-gen)
via lab/scorer.evaluate, plus strictly-cheaper cost check vs the current best. Adoption
is atomic (fcntl lock) so many agents can adopt concurrently.

  python work/gate.py check <task_num> <candidate.onnx>          # read-only verdict (JSON)
  python work/gate.py adopt <task_num> <candidate.onnx> --tag t  # validate + adopt if cheaper
  python work/gate.py status                                     # pending swaps vs baseline
  python work/gate.py sweep                                      # gate everything in work/candidates/

Verdict JSON: {ok, adopted?, ready, cost, points, best_cost, gain, error}
Candidates dropped in work/candidates/ must be named taskNNN.<tag>.onnx.
Adopted nets are saved PRUNED to work/best/taskNNN.onnx; originals move to
work/adopted/ or work/rejected/ (sweep mode).
"""
import sys, os, json, csv, glob, fcntl, shutil, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab"):
    d = str(ROOT / _p)
    if d not in sys.path:
        sys.path.insert(0, d)
import onnx           # noqa: E402
import scorer         # noqa: E402
import build_final    # noqa: E402

WORK = ROOT / "work"
BEST = WORK / "best"
COSTS = WORK / "costs.json"
LOCK = WORK / ".gate.lock"
LOG = WORK / "gate_log.csv"

# Tasks whose nets cannot be evaluated by the LOCAL onnxruntime (fp16 Max/Min(13)
# unimplemented on this mac build, etc). They are Kaggle-verified in the baseline;
# we cannot compare costs locally -> candidates are refused (route via Kaggle only).
LOCAL_UNEVALUABLE = {74, 96, 115, 117, 146, 286, 287, 325}


def _load_costs():
    if COSTS.exists():
        return {int(k): v for k, v in json.load(open(COSTS)).items()}
    # bootstrap from scoreboard.csv (baseline build)
    out = {}
    for r in csv.DictReader(open(ROOT / "scoreboard.csv")):
        n = int(r["task"])
        out[n] = {"cost": float(r["cost"]) if r["cost"] else None,
                  "points": float(r["points"]) if r["points"] else None,
                  "tag": "canon"}
    json.dump({str(k): v for k, v in out.items()}, open(COSTS, "w"), indent=0)
    return out


def evaluate_candidate(n, path):
    task_json = ROOT / "neurogolf-2026" / f"task{n:03d}.json"
    if not task_json.exists():
        return None, {"ok": False, "error": f"no benchmark json for task {n}"}
    task = json.load(open(task_json))
    try:
        model = build_final.prune_unused(onnx.load(str(path)))
        r = scorer.evaluate(model, task, run_examples=True)
    except Exception as e:  # noqa: BLE001
        return None, {"ok": False, "error": f"evaluate crashed: {e}"}
    return model, r


def check(n, path):
    costs = _load_costs()
    bc = (costs.get(n) or {}).get("cost")
    if n in LOCAL_UNEVALUABLE:
        return {"ok": False, "error": "task locally unevaluable (fp16 op gap) - Kaggle-only"}
    model, r = evaluate_candidate(n, path)
    if model is None:
        return r
    out = {"ok": bool(r.get("ready")), "ready": r.get("ready"), "cost": r.get("cost"),
           "points": r.get("points"), "best_cost": bc, "error": r.get("error")}
    if r.get("ready") and r.get("cost") is not None and bc is not None:
        out["gain"] = round((r["points"] or 0) - (costs[n]["points"] or 0), 4)
        out["cheaper"] = r["cost"] < bc
    return out


def adopt(n, path, tag="agent"):
    if n in LOCAL_UNEVALUABLE:
        return {"ok": False, "adopted": False,
                "error": "task locally unevaluable (fp16 op gap) - Kaggle-only"}
    model, r = evaluate_candidate(n, path)
    if model is None:
        return {**r, "adopted": False}
    if not r.get("ready"):
        return {"ok": False, "adopted": False, "ready": False, "cost": r.get("cost"),
                "error": r.get("error") or "not exact on full benchmark"}
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        costs = _load_costs()
        bc = (costs.get(n) or {}).get("cost")
        if bc is None:
            fcntl.flock(lk, fcntl.LOCK_UN)
            return {"ok": False, "adopted": False, "error": "baseline cost unknown"}
        if r["cost"] >= bc:
            fcntl.flock(lk, fcntl.LOCK_UN)
            return {"ok": True, "adopted": False, "ready": True, "cost": r["cost"],
                    "best_cost": bc, "error": f"not cheaper ({r['cost']} >= {bc})"}
        gain = (r["points"] or 0) - (costs[n]["points"] or 0)
        onnx.save(model, str(BEST / f"task{n:03d}.onnx"))
        costs[n] = {"cost": r["cost"], "points": r["points"], "tag": tag}
        json.dump({str(k): v for k, v in costs.items()}, open(COSTS, "w"), indent=0)
        newlog = not LOG.exists()
        with open(LOG, "a", newline="") as f:
            w = csv.writer(f)
            if newlog:
                w.writerow(["task", "tag", "old_cost", "new_cost", "gain"])
            w.writerow([n, tag, int(bc), int(r["cost"]), f"{gain:.4f}"])
        fcntl.flock(lk, fcntl.LOCK_UN)
    try:  # re-queue scheduler: an adoption resets the task's dry streak
        import scheduler
        scheduler.note_adoption(n, old=bc, new=r["cost"], tag=tag)
    except Exception:  # noqa: BLE001
        pass
    return {"ok": True, "adopted": True, "cost": r["cost"], "points": r["points"],
            "best_cost": bc, "gain": round(gain, 4)}


def status():
    costs = _load_costs()
    base = {}
    for r in csv.DictReader(open(ROOT / "scoreboard.csv")):
        if r["cost"]:
            base[int(r["task"])] = (float(r["cost"]), float(r["points"]))
    pend = []
    for n, v in sorted(costs.items()):
        if n in base and v.get("cost") is not None and v["cost"] < base[n][0] - 0.5:
            pend.append({"task": n, "path": str(BEST / f"task{n:03d}.onnx"),
                         "gain": round((v["points"] or 0) - base[n][1], 3),
                         "tag": v.get("tag", "?")})
    pend.sort(key=lambda x: -x["gain"])
    tot = sum(p["gain"] for p in pend)
    print(json.dumps({"pending_swaps": pend, "n": len(pend), "sum_gain": round(tot, 2)}, indent=1))
    return pend


def sweep():
    pat = re.compile(r"task0*(\d+)\.(.+)\.onnx$")
    results = []
    for fp in sorted(glob.glob(str(WORK / "candidates" / "task*.onnx"))):
        m = pat.search(os.path.basename(fp))
        if not m:
            continue
        n, tag = int(m.group(1)), m.group(2)
        v = adopt(n, fp, tag=tag)
        dest = WORK / ("adopted" if v.get("adopted") else "rejected")
        try:
            shutil.move(fp, dest / os.path.basename(fp))
            if not v.get("adopted"):
                with open(dest / (os.path.basename(fp) + ".why"), "w") as f:
                    f.write(json.dumps(v))
        except OSError:
            pass
        print(f"task{n:03d} [{tag}]: "
              + ("ADOPTED gain +" + str(v.get("gain")) if v.get("adopted")
                 else "rejected: " + str(v.get("error"))), flush=True)
        results.append((n, tag, v))
    print(f"\nsweep done: {sum(1 for *_, v in results if v.get('adopted'))}"
          f"/{len(results)} adopted")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
    elif sys.argv[1] == "check":
        print(json.dumps(check(int(sys.argv[2]), sys.argv[3]), indent=1))
    elif sys.argv[1] == "adopt":
        tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "agent"
        print(json.dumps(adopt(int(sys.argv[2]), sys.argv[3], tag=tag), indent=1))
    elif sys.argv[1] == "status":
        status()
    elif sys.argv[1] == "sweep":
        sweep()
    else:
        print(__doc__)

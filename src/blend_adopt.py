"""Per-task-MAX blend: score candidate ONNX nets (from a community kernel/dataset)
against OUR current solution and report/adopt only the ones that are READY (exact on
train+test+arc-gen) AND strictly cheaper than what we ship for that task.

  python src/blend_adopt.py <dir-or-zip> [--apply] [--min-gain 0.05]

Without --apply it's a DRY RUN (reports adoptions + total local delta). With --apply it
backs up solved_*, copies adopted nets into solved_onnx/, and removes any pricier competing
spec so the cheaper net ships. Kaggle-gate afterward before trusting the gain.
"""
import sys, os, csv, json, glob, math, argparse, zipfile, tempfile, shutil, re, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab"):
    _d = str(ROOT / _p)
    if _d not in sys.path:
        sys.path.insert(0, _d)
import scorer, build_final
import onnx

def our_costs(scoreboard="scoreboard.csv"):
    d = {}
    p = ROOT / scoreboard
    if not p.exists(): p = ROOT / "scoreboard_verified_6285.csv"
    for r in csv.DictReader(open(p)):
        if r.get("ready") == "True" and r.get("cost") and r.get("points"):
            d[int(r["task"])] = (float(r["cost"]), float(r["points"]))
    return d

def candidate_onnx(src):
    """Return {task_num: path} from a dir or zip (recursively finds taskNNN.onnx)."""
    src = str(src); workdir = None
    if src.endswith(".zip"):
        workdir = tempfile.mkdtemp(prefix="blend_")
        with zipfile.ZipFile(src) as z: z.extractall(workdir)
        base = workdir
    else:
        base = src
    out = {}
    for fp in glob.glob(os.path.join(base, "**", "task*.onnx"), recursive=True):
        m = re.search(r"task0*(\d+)\.onnx$", os.path.basename(fp))
        if m:
            n = int(m.group(1))
            out.setdefault(n, fp)   # first wins
    # also unzip any nested submission.zip
    for zp in glob.glob(os.path.join(base, "**", "*.zip"), recursive=True):
        try:
            d2 = tempfile.mkdtemp(prefix="blend_z_")
            with zipfile.ZipFile(zp) as z: z.extractall(d2)
            for fp in glob.glob(os.path.join(d2, "**", "task*.onnx"), recursive=True):
                m = re.search(r"task0*(\d+)\.onnx$", os.path.basename(fp))
                if m: out.setdefault(int(m.group(1)), fp)
        except Exception: pass
    return out, workdir

def score_candidate(path, n):
    task = json.load(open(ROOT / "neurogolf-2026" / f"task{n:03d}.json"))
    try:
        m = build_final.prune_unused(onnx.load(path))
        r = scorer.evaluate(m, task, run_examples=True)
        return r
    except Exception as e:
        return {"ready": False, "error": str(e)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("--apply", action="store_true")
    ap.add_argument("--min-gain", type=float, default=0.05)
    ap.add_argument("--report-json", default=None,
                    help="also write the adoption list as JSON (for staging into the gate)")
    a = ap.parse_args()
    ours = our_costs()
    cands, workdir = candidate_onnx(a.src)
    print(f"candidate nets found: {len(cands)} | our ready tasks: {len(ours)}")
    adopt = []; no_local = []; checked = 0
    import json as _json
    for n, path in sorted(cands.items()):
        if n not in ours:
            # ours is Kaggle-verified but locally unevaluable (fp16 Max ORT gap) —
            # no local cost to compare; the gate refuses these tasks anyway
            no_local.append(n)
            continue
        oc, op = ours.get(n, (float("inf"), 0.0))
        checked += 1
        _tj = ROOT / "neurogolf-2026" / f"task{n:03d}.json"
        if not _tj.exists():   # skip phantom task ids (task000 / 401) not in our benchmark
            continue
        # PASS 1 (fast): cost only, one dummy inference -- skip if not cheaper than ours
        task = _json.load(open(_tj))
        try:
            import onnx as _onnx
            m = build_final.prune_unused(_onnx.load(path))
            rc = scorer.evaluate(m, task, run_examples=False)
        except Exception:
            continue
        if not rc.get("cost") or rc["cost"] >= oc: continue
        # PASS 2 (full): verify READY on all train+test+arc-gen
        r = scorer.evaluate(m, task, run_examples=True)
        if not r.get("ready") or r.get("cost") is None: continue
        gain = (r["points"] or 0) - op
        if r["cost"] < oc and gain >= a.min_gain:
            adopt.append((n, oc, r["cost"], op, r["points"], gain, path))
    adopt.sort(key=lambda x: -x[5])
    print(f"\nADOPTIONS (their net ready AND cheaper than ours, gain>={a.min_gain}): {len(adopt)}")
    print("task   ourcost   theircost   ourpts  theirpts   +gain")
    tot = 0.0
    for n, oc, tc, op, tp, g, _ in adopt:
        tot += g
        print(f"{n:>4} {int(oc):>9} {int(tc):>9}    {op:.2f}    {tp:.2f}   +{g:.2f}")
    print(f"\nTOTAL local gain if all adopted: +{tot:.1f}  (checked {checked} candidate nets)")
    if no_local:
        print(f"skipped {len(no_local)} tasks with no local cost (LOCAL_UNEVALUABLE — "
              f"compare on Kaggle in isolation): {no_local}")
    if a.report_json:
        _json.dump([{"task": n, "our": oc, "their": tc, "gain": round(g, 4), "path": p}
                    for n, oc, tc, op, tp, g, p in adopt],
                   open(a.report_json, "w"), indent=1)
    if a.apply and adopt:
        ts = "blend_pre_apply_backup.tgz"
        os.system(f"cd {ROOT} && tar -czf {ts} solved_specs solved_onnx")
        for n, oc, tc, op, tp, g, path in adopt:
            shutil.copy(path, ROOT / "solved_onnx" / f"task{n:03d}.onnx")
            sp = ROOT / "solved_specs" / f"task{n:03d}.json"
            if sp.exists(): sp.unlink()   # cheaper onnx wins; drop pricier spec
        print(f"APPLIED {len(adopt)} adoptions (backup {ts}). Run build_final.py then Kaggle-gate.")
    if workdir: shutil.rmtree(workdir, ignore_errors=True)

if __name__ == "__main__":
    main()

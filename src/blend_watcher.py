"""Watch Kaggle for public NeuroGolf solutions and blend them per-task-MAX into ours.

TIER 1 (default): discover new/updated public kernels + datasets, fetch them, dry-run the
  per-task-MAX blend vs our current solution, and REPORT/notify the gain (no changes shipped).
TIER 2 (--auto): if the cumulative blend gain >= --threshold, APPLY it (backup first),
  build_final, Kaggle-GATE (upload, keep iff publicScore rises else revert), then notify.

  python src/blend_watcher.py                 # tier 1: discover + report
  python src/blend_watcher.py --auto          # tier 2: + apply + gate winners
  python src/blend_watcher.py --top 40 --threshold 3

Schedule daily:  0 8 * * * cd <repo> && python src/blend_watcher.py >> watcher.log 2>&1
"""
import sys, os, csv, json, io, glob, re, math, subprocess, shutil, zipfile, pathlib, argparse, time, hashlib
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, as_completed
ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab"):
    _d = str(ROOT / _p)
    if _d not in sys.path:
        sys.path.insert(0, _d)
import scorer, build_final, onnx

KAGGLE = shutil.which("kaggle") or "kaggle"
COMP = "neurogolf-2026"
SEEN = ROOT / "watcher_seen.json"
TMP = ROOT / "tmp" / "watcher"

def _run(args):
    return subprocess.run(args, capture_output=True, text=True).stdout

def discover(top):
    """Return [{ref,type,stamp}] for candidate public kernels + datasets."""
    out = []
    for sort in ("scoreDescending", "dateRun"):
        rows = list(csv.DictReader(io.StringIO(_run(
            [KAGGLE, "kernels", "list", "--competition", COMP, "--sort-by", sort,
             "--page-size", str(top), "-v"]))))
        for r in rows:
            if r.get("ref"): out.append({"ref": r["ref"], "type": "kernel",
                                         "stamp": r.get("lastRunTime", "")})
    rows = list(csv.DictReader(io.StringIO(_run(
        [KAGGLE, "datasets", "list", "-s", "neurogolf", "-v"]))))
    for r in rows:
        if r.get("ref"): out.append({"ref": r["ref"], "type": "dataset",
                                     "stamp": r.get("lastUpdated", "")})
    # dedupe by ref keeping first
    seen = {}; uniq = []
    for r in out:
        if r["ref"] not in seen: seen[r["ref"]] = 1; uniq.append(r)
    return uniq

def fetch(ref, kind):
    d = TMP / ref.replace("/", "__"); d.mkdir(parents=True, exist_ok=True)
    if list(d.glob("**/task*.onnx")) or list(d.glob("**/*.zip")):
        return d   # already fetched in a prior (crashed) run -- reuse cache
    if kind == "kernel":
        _run([KAGGLE, "kernels", "output", ref, "-p", str(d)])
    else:
        _run([KAGGLE, "datasets", "download", ref, "-p", str(d), "--unzip"])
    return d

def cand_onnx(d):
    """task_num -> onnx path, recursing into dirs and any *.zip (with persistent cached extracts)."""
    out = {}
    def add(base):
        for fp in glob.glob(os.path.join(base, "**", "task*.onnx"), recursive=True):
            m = re.search(r"task0*(\d+)\.onnx$", os.path.basename(fp))
            if m: out.setdefault(int(m.group(1)), fp)
    add(str(d))
    for zp in glob.glob(os.path.join(str(d), "**", "*.zip"), recursive=True):
        # persistent cached extract (avoid re-unzip + no tempdir leaks on every run)
        try:
            xd = d / ("_x_" + hashlib.md5(str(zp).encode()).hexdigest()[:8])
            if not xd.exists():
                xd.mkdir(parents=True, exist_ok=True)
                zipfile.ZipFile(zp).extractall(str(xd))
            add(str(xd))
        except Exception: pass
    return out

def our_costs():
    sb = ROOT / "scoreboard.csv"
    if not sb.exists(): sb = ROOT / "scoreboard_verified_6285.csv"
    # skip ready rows with empty cost (LOCAL_UNEVALUABLE: local ORT can't run them)
    return {int(r["task"]): (float(r["cost"]), float(r["points"]))
            for r in csv.DictReader(open(sb))
            if r.get("ready") == "True" and r.get("cost") and r.get("points")}

def blend_eval(sources, ours, jobs=4):
    """Per-task-MAX over {ours} ∪ sources. Return {task:(theircost,theirpts,path,gain)}.

    Evaluations are parallelized with mp.Pool (each worker does cheap cost probe then full).
    """
    bytask = {}
    for d in sources:
        for n, fp in cand_onnx(d).items():
            bytask.setdefault(n, []).append(fp)

    jobs_list = []
    for n, paths in bytask.items():
        tj = ROOT / "neurogolf-2026" / f"task{n:03d}.json"
        if not tj.exists():   # skip task000 / 401 / phantom tasks not in our 1-400 benchmark
            continue
        oc, op = ours.get(n, (1e18, 0.0))
        jobs_list.append((n, paths, oc, op))
    if not jobs_list:
        return {}

    wins = {}
    nworkers = max(1, min(jobs, len(jobs_list), (os.cpu_count() or 4)))
    print(f"[watcher] evaluating candidates across {len(jobs_list)} tasks with {nworkers} workers...")
    print("  (only top 5 cheap candidates per task get full scoring; 90s timeout per candidate)")
    done = 0
    with mp.Pool(nworkers) as pool:
        for n, res in pool.imap_unordered(_eval_task, jobs_list, chunksize=1):
            done += 1
            if res is not None:
                wins[n] = res
            if done % 20 == 0 or res is not None:
                tag = f"  WIN task{n:03d}" if res else ""
                print(f"  [{done}/{len(jobs_list)}]{tag}", flush=True)
    if done:
        print(f"[watcher] finished evaluating {done} tasks ({len(wins)} wins)")
    return wins


# Tasks where our current local score is missing/unreliable (local ORT struggles).
# Public candidates may still be worth trying, but we protect them with timeouts.
LOCAL_UNEVALUABLE = {74, 96, 115, 117, 146, 286, 287, 325}


class _Timeout(Exception):
    pass


def _alarm(_sig, _frm):
    raise _Timeout()


def _eval_task(args):
    """Top-level worker (must be picklable for mp.Pool on spawn)."""
    n, paths, oc, op = args
    import hashlib
    import signal
    import onnx
    import scorer
    import build_final

    tj = ROOT / "neurogolf-2026" / f"task{n:03d}.json"
    if not tj.exists():
        return n, None
    task = json.load(open(tj))

    # dedupe identical nets across sources (same blend lineage) -> score each once
    seenh = set()
    uniq = []
    for fp in paths:
        try:
            h = hashlib.md5(open(fp, "rb").read()).hexdigest()
        except Exception:
            continue
        if h not in seenh:
            seenh.add(h)
            uniq.append(fp)

    # Do cheap probes on everything first
    cheap = []
    for fp in uniq:
        try:
            m = build_final.prune_unused(onnx.load(fp))
            rc = scorer.evaluate(m, task, run_examples=False)
            c = rc.get("cost")
            if c and c < oc:
                cheap.append((c, fp))
        except Exception:
            continue

    if not cheap:
        return n, None

    # Only full-eval the most promising ones (top 5 by cheap cost).
    # This avoids burning time on 10+ near-identical public variants.
    cheap.sort()  # cheapest first
    to_full = cheap[:5]

    best = None
    signal.signal(signal.SIGALRM, _alarm)
    for c, fp in to_full:
        if best and c >= best[0]:
            break
        try:
            signal.alarm(90)  # generous per-candidate timeout
            m = build_final.prune_unused(onnx.load(fp))  # reload fresh
            r = scorer.evaluate(m, task, run_examples=True)
            if r.get("ready") and r["cost"] < oc:
                if best is None or r["cost"] < best[0]:
                    best = (r["cost"], r["points"], fp)
        except _Timeout:
            # one slow/bad net; don't let it kill the whole run
            continue
        except Exception:
            continue
        finally:
            signal.alarm(0)

    if best:
        return n, (best[0], best[1], best[2], best[1] - op)
    return n, None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", action="store_true", help="Tier 2: apply + Kaggle-gate winners")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--threshold", type=float, default=3.0)
    ap.add_argument("--jobs", type=int, default=4, help="parallel workers for ONNX evals (default 4)")
    a = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    seen = json.loads(SEEN.read_text()) if SEEN.exists() else {}
    srcs = discover(a.top)
    new = [s for s in srcs if seen.get(s["ref"]) != s["stamp"]]
    print(f"[watcher] {len(srcs)} public sources, {len(new)} new/updated")
    if not new:
        print("[watcher] nothing new."); return
    dirs = []
    if new:
        def _do_fetch(s):
            try:
                d = fetch(s["ref"], s["type"])
                print(f"  fetched {s['type']}: {s['ref']}")
                return d
            except Exception as e:
                print(f"  fetch FAIL {s['ref']}: {e}")
                return None
        # Fetch concurrency: use up to --jobs (or 6) so slow kernels don't block everything as badly
        maxw = min(max(1, a.jobs), 8, len(new))
        with ThreadPoolExecutor(max_workers=maxw) as ex:
            futs = [ex.submit(_do_fetch, s) for s in new]
            for fut in as_completed(futs):
                d = fut.result()
                if d is not None:
                    dirs.append(d)

    # Only keep sources that actually produced something useful (many public kernels are just EDA/discussion
    # and have no task*.onnx or submission zips). This avoids wasting huge amounts of time scoring empty dirs.
    useful = []
    for d in dirs:
        has_onnx = bool(list(d.glob("**/task*.onnx")))
        has_zip = bool(list(d.glob("**/*.zip")))
        if has_onnx or has_zip:
            useful.append(d)
        else:
            print(f"  (no task*.onnx or *.zip found under {d.name}, skipping)")
    if len(useful) != len(dirs):
        print(f"[watcher] {len(useful)}/{len(dirs)} fetched sources actually contain candidate models")
    dirs = useful
    ours = our_costs()
    wins = blend_eval(dirs, ours, jobs=a.jobs)
    gain = sum(w[3] for w in wins.values())
    print(f"[watcher] blend would improve {len(wins)} tasks, +{gain:.1f} local -> ~{6289.9+gain:.1f}")
    for n,(c,p,fp,g) in sorted(wins.items(), key=lambda x:-x[1][3])[:15]:
        print(f"    task{n:03d} +{g:.2f}  (cost->{int(c)})  {fp.split('watcher/')[-1][:40]}")
    for s in new: seen[s["ref"]] = s["stamp"]
    SEEN.write_text(json.dumps(seen, indent=0))
    if a.auto and gain >= a.threshold:
        print(f"[watcher] AUTO: gain {gain:.1f} >= {a.threshold}; applying + gating...")
        os.system(f"cd {ROOT} && tar -czf blend_watcher_backup.tgz solved_specs solved_onnx")
        for n,(c,p,fp,g) in wins.items():
            shutil.copy(fp, ROOT / "solved_onnx" / f"task{n:03d}.onnx")
            sp = ROOT / "solved_specs" / f"task{n:03d}.json"
            if sp.exists(): sp.unlink()
        subprocess.run([sys.executable, str(ROOT / "scripts" / "build_final.py")])
        print("[watcher] APPLIED + rebuilt. Kaggle-gate: upload submission.zip and verify "
              "publicScore rises; if not, `tar -xzf blend_watcher_backup.tgz`.")
        # (auto-upload intentionally left as the one manual confirm; uncomment to fully automate)
        # subprocess.run([KAGGLE,"competitions","submit","-c",COMP,"-f","submission.zip","-m","watcher blend"])
    elif a.auto:
        print(f"[watcher] AUTO: gain {gain:.1f} < {a.threshold}; no change.")

if __name__ == "__main__":
    main()

"""Blend sweep: find public nets strictly cheaper than ours, fully exact locally.

Scans tmp/watcher/* (and nested zips) for taskNNN.onnx, dedupes (md5, incl. vs our
baseline), evaluates cost-first then full-exactness, and writes the per-task best
to work/blend_winners.json + copies them into work/candidates/ for gate sweep.

  python work/blend_sweep.py [--jobs 8]
"""
import sys, os, json, csv, glob, re, hashlib, tempfile, zipfile, shutil, pathlib, argparse
import multiprocessing as mp

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab"):
    d = str(ROOT / _p)
    if d not in sys.path:
        sys.path.insert(0, d)

WORK = ROOT / "work"
LOCAL_UNEVALUABLE = {74, 96, 115, 117, 146, 286, 287, 325}
WALLS = {18, 46, 66, 76, 96, 101, 133, 145, 157, 158, 205, 209, 219, 233, 255, 277, 285,
         319, 349, 361, 366, 396, 23, 34, 44, 71, 74, 77, 80, 86, 90, 118, 170, 208, 216,
         243, 264, 265, 271, 275, 280, 286, 363, 367, 383, 392, 54}


def collect():
    """{task: [(path, srcslug)]} across watcher dirs, recursing into zips once."""
    srcs = [pathlib.Path(p) for p in glob.glob(str(ROOT / "tmp" / "watcher" / "*")) if os.path.isdir(p)]
    bytask = {}
    pat = re.compile(r"task0*(\d+)\.onnx$")

    def add(base, slug):
        for fp in glob.glob(os.path.join(str(base), "**", "task*.onnx"), recursive=True):
            m = pat.search(os.path.basename(fp))
            if m:
                bytask.setdefault(int(m.group(1)), []).append((fp, slug))

    for d in srcs:
        slug = d.name.split("__")[0][:12]
        add(d, slug)
        for zp in glob.glob(os.path.join(str(d), "**", "*.zip"), recursive=True):
            xd = d / ("_x_" + hashlib.md5(zp.encode()).hexdigest()[:8])
            if not xd.exists():
                try:
                    xd.mkdir()
                    zipfile.ZipFile(zp).extractall(str(xd))
                except Exception:
                    continue
            add(xd, slug)
    return bytask


class _Timeout(Exception):
    pass


def _alarm(_sig, _frm):
    raise _Timeout()


def eval_task(args):
    n, paths, our_cost, our_pts = args
    rf = ROOT / "work" / "blend_results" / f"task{n:03d}.json"
    if rf.exists():  # resume: already evaluated in a prior (crashed) run
        try:
            return (n, json.load(open(rf)) or None)
        except Exception:
            pass
    import signal
    import onnx
    import scorer
    import build_final
    signal.signal(signal.SIGALRM, _alarm)
    task = json.load(open(ROOT / "neurogolf-2026" / f"task{n:03d}.json"))
    ours_md5 = None
    bp = ROOT / "work" / "best" / f"task{n:03d}.onnx"
    if bp.exists():
        ours_md5 = hashlib.md5(open(bp, "rb").read()).hexdigest()
    seen, best = set(), None
    for fp, slug in paths:
        try:
            h = hashlib.md5(open(fp, "rb").read()).hexdigest()
        except OSError:
            continue
        if h in seen or h == ours_md5:
            continue
        seen.add(h)
        try:
            signal.alarm(60)
            m = build_final.prune_unused(onnx.load(fp))
            rc = scorer.evaluate(m, task, run_examples=False)
            c = rc.get("cost")
            if not c or c >= our_cost or (best and c >= best[0]):
                continue
            r = scorer.evaluate(m, task, run_examples=True)
            if r.get("ready") and r["cost"] < our_cost and (not best or r["cost"] < best[0]):
                best = (r["cost"], r["points"], fp, slug)
        except (_Timeout, Exception):  # noqa: BLE001
            continue
        finally:
            signal.alarm(0)
    out = None
    if best:
        out = {"cost": best[0], "points": best[1], "path": best[2], "src": best[3],
               "gain": round(best[1] - our_pts, 3), "wall": n in WALLS}
    json.dump(out, open(rf, "w"))
    return (n, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    costs = {int(k): v for k, v in json.load(open(WORK / "costs.json")).items()}
    (WORK / "blend_results").mkdir(exist_ok=True)
    skip = {int(x) for x in os.environ.get("BLEND_SKIP", "").split(",") if x.strip().isdigit()}
    bytask = collect()
    jobs = []
    for n, paths in sorted(bytask.items()):
        if n in LOCAL_UNEVALUABLE or n in skip or n not in costs or costs[n].get("cost") is None:
            continue
        if not (ROOT / "neurogolf-2026" / f"task{n:03d}.json").exists():
            continue
        jobs.append((n, paths, costs[n]["cost"], costs[n]["points"] or 0))
    print(f"evaluating {sum(len(p) for _, p, _, _ in jobs)} nets across {len(jobs)} tasks...",
          flush=True)
    res = []
    with mp.Pool(a.jobs, maxtasksperchild=8) as pool:
        for i, out in enumerate(pool.imap_unordered(eval_task, jobs, chunksize=1)):
            res.append(out)
            if (i + 1) % 25 == 0 or out[1]:
                n, w = out
                tag = f"WIN task{n:03d} +{w['gain']}" if w else ""
                print(f"[{i+1}/{len(jobs)}] {tag}", flush=True)
    wins = {n: w for n, w in res if w}
    json.dump(wins, open(WORK / "blend_winners.json", "w"), indent=1)
    tot = sum(w["gain"] for w in wins.values())
    nw = sum(1 for w in wins.values() if w["wall"])
    print(f"winners: {len(wins)} tasks (+{tot:.2f} local pts; {nw} on WALL tasks)")
    for n, w in sorted(wins.items(), key=lambda x: -x[1]["gain"]):
        print(f"  task{n:03d} +{w['gain']:5.2f}  cost {int(costs[n]['cost'])} -> {int(w['cost'])}"
              f"  [{w['src']}]{' WALL' if w['wall'] else ''}")
        dst = WORK / "candidates" / f"task{n:03d}.blend-{w['src']}.onnx"
        shutil.copy(w["path"], dst)
    print("copied winners into work/candidates/ — run: python work/gate.py sweep")


if __name__ == "__main__":
    main()

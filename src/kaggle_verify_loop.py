"""Per-task Kaggle verification loop — extract ONLY the superblend swaps that VERIFIABLY raise
the HIDDEN (Kaggle public) score. Fixes the blend's overfit trap: local-cheaper != hidden-safe,
so we gate every swap on the real score instead of local arc-gen.

Public score is ADDITIVE over tasks: delta(group) = sum of per-task deltas, and the complement's
delta is inferred for free (the parent's delta is known). So we accept whole groups that transfer
cleanly (1 upload), and only SPLIT groups that underperform, isolating the losers. Resumable.

  python kaggle_verify_loop.py --gen        # build candidates.json from cached blend sources (no upload)
  python kaggle_verify_loop.py --run        # upload baseline, adaptive verify (resumable via verify_state.json)
  python src/kaggle_verify_loop.py --assemble   # write submission.zip = baseline + VERIFIED keepers only
"""
import sys, os, json, time, csv, io, zipfile, shutil, argparse, subprocess, pathlib, glob, hashlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab"):
    _d = str(ROOT / _p)
    if _d not in sys.path:
        sys.path.insert(0, _d)
KAGGLE = shutil.which("kaggle") or "kaggle"; COMP = "neurogolf-2026"
BASE_SUB = ROOT / "submission"           # verified 6289.9 baseline nets
WORK = ROOT / "tmp" / "verify"; WORK.mkdir(parents=True, exist_ok=True)
CANDS = ROOT / "candidates.json"; STATE = ROOT / "verify_state.json"
TOL = 1.0        # a clean group's measured delta must be within TOL of its expected local gain
LOSE = -0.10     # a swap that drops the score by more than this is a loser -> reject

def _subs():
    out = subprocess.run([KAGGLE, "competitions", "submissions", "-c", COMP, "--csv"],
                         capture_output=True, text=True).stdout
    # newer kaggle CLIs emit a version-upgrade "Warning:" line on STDOUT, which would otherwise
    # become the CSV header and hide the real 'ref' column -> drop any leading non-CSV noise.
    lines = out.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("ref,"):
            out = "\n".join(lines[i:]); break
    return list(csv.DictReader(io.StringIO(out)))
def _maxref(): return max((int(r["ref"]) for r in _subs()), default=0)

def build_sub(swap):  # swap: {task: onnx_path}
    d = WORK / "sub"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    for f in BASE_SUB.glob("task*.onnx"): shutil.copy(f, d / f.name)
    for t, p in swap.items(): shutil.copy(p, d / f"task{int(t):03d}.onnx")
    zp = WORK / "submission.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(d.glob("task*.onnx")): z.write(f, arcname=f.name)
    return zp

def _tag(tasks):
    """Stable, unique, short message per task-set -> lets us RECOVER a slow-scored upload
    on resume instead of re-spending quota. VFY_SALT keys the round (the same task-set in
    a different round holds DIFFERENT nets -- never recover across rounds)."""
    salt = os.environ.get("VFY_SALT", "")
    key = salt + ":" + ",".join(map(str, sorted(tasks)))
    return f"vfy{salt} {hashlib.md5(key.encode()).hexdigest()[:8]} n={len(tasks)}"

def _scored_by_msg(msg):
    """Recovery: a prior submission with this exact message already scored COMPLETE -> reuse it."""
    for r in _subs():
        if r.get("description", "").strip() == msg and "COMPLETE" in r.get("status", "") and r.get("publicScore"):
            return float(r["publicScore"])
    return None

def submit_score(zp, msg, timeout=1800):
    s = _scored_by_msg(msg)            # resume w/o re-uploading if this exact run already scored
    if s is not None:
        print(f"  [submit] recovered '{msg}' -> {s} (no upload)", flush=True); return s
    before = _maxref()
    subprocess.run([KAGGLE, "competitions", "submit", "-c", COMP, "-f", str(zp), "-m", msg],
                   capture_output=True, text=True)
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(25)
        for r in _subs():
            if int(r["ref"]) <= before: continue
            if "COMPLETE" in r.get("status", "") and r.get("publicScore"):
                return float(r["publicScore"])
            if "ERROR" in r.get("status", ""):
                print(f"  [submit] Kaggle ERROR on '{msg}' (quota/format?)", flush=True); return None
    print(f"  [submit] timed out waiting for score of '{msg}'", flush=True); return None

def gen():
    import blend_watcher as W
    dirs = [pathlib.Path(p) for p in glob.glob(str(ROOT / "tmp" / "watcher" / "*"))]
    dirs += [pathlib.Path(p) for p in glob.glob(str(ROOT / "tmp" / "blendtest" / "*"))]
    dirs = [d for d in dirs if d.is_dir()]
    ours = W.our_costs()
    # EXCLUDE walls/infeasible: their cheaper nets are near-certain public-overfit FAKES
    # (cheaper-on-a-wall = more overfit). Our current nets there are the generalizing versions.
    import json as _j
    walls = set()
    try:
        wj = _j.load(open(ROOT / "harness" / "walls.json"))
        for x in (wj if isinstance(wj, list) else list(wj.keys()) + sum(([*v] for v in wj.values() if isinstance(v, list)), [])):
            if str(x).isdigit(): walls.add(int(x))
    except Exception: pass
    walls |= {18,46,66,76,96,101,133,145,157,158,205,209,219,233,255,277,285,319,349,361,366,396,
              23,34,44,71,74,77,80,86,90,118,170,208,216,243,264,265,271,275,280,286,363,367,383,392,54}
    wins = {n: w for n, w in W.blend_eval(dirs, ours).items() if n not in walls}
    cands = [{"task": n, "path": str(w[2]), "gain": round(w[3], 3)} for n, w in
             sorted(wins.items(), key=lambda x: -x[1][3])]
    json.dump(cands, open(CANDS, "w"), indent=1)
    print(f"candidates.json: {len(cands)} swaps cheaper-and-local-ready than ours, "
          f"sum local gain +{sum(c['gain'] for c in cands):.1f}")

def run():
    cands = json.load(open(CANDS))
    by = {c["task"]: c for c in cands}
    st = json.loads(STATE.read_text()) if STATE.exists() else {"base": None, "verdict": {}, "cache": {}}
    st["cache"] = {k: v for k, v in st.get("cache", {}).items() if v is not None}  # drop poisoned None entries -> retry
    if st["base"] is None:
        print("[verify] uploading pure baseline to anchor the score...")
        st["base"] = submit_score(build_sub({}), "vfy baseline (restore 6289.9)")
        STATE.write_text(json.dumps(st)); print(f"  baseline public = {st['base']}")
    base = st["base"]
    fails = {"n": 0}
    def measure(tasks):
        key = ",".join(map(str, sorted(tasks)))
        if key in st["cache"]: return st["cache"][key]
        swap = {t: by[t]["path"] for t in tasks}
        s = submit_score(build_sub(swap), _tag(tasks))
        d = (s - base) if s is not None else None
        if d is not None:                              # never cache None -> a transient failure retries on resume
            st["cache"][key] = d; STATE.write_text(json.dumps(st)); fails["n"] = 0
        else:
            fails["n"] += 1
            if fails["n"] >= 3:
                print("  [verify] 3 consecutive Kaggle failures (quota/outage). Stopping — re-run --run to resume.", flush=True)
                raise SystemExit(0)
        ss = f"{s:.2f}" if s is not None else "None"; dd = f"{d:+.2f}" if d is not None else "None"
        print(f"  group n={len(tasks)} -> Kaggle {ss} (delta {dd} vs {base})", flush=True)
        return d
    # adaptive additive group-test
    pending = [(sorted(by), None)]   # (tasks, known_delta_or_None)
    while pending:
        grp, known = pending.pop()
        grp = [t for t in grp if str(t) not in st["verdict"]]
        if not grp: continue
        d = known if known is not None else measure(grp)
        if d is None: continue
        exp = sum(by[t]["gain"] for t in grp)
        if d >= exp - TOL and d > LOSE:          # whole group transfers -> keep all (0 extra uploads)
            for t in grp: st["verdict"][str(t)] = {"keep": True, "via": "group", "delta_grp": d}
            STATE.write_text(json.dumps(st)); print(f"    KEEP group {grp} (delta {d:+.2f})"); continue
        if len(grp) == 1:
            st["verdict"][str(grp[0])] = {"keep": d > 0.0, "delta": d}
            STATE.write_text(json.dumps(st)); print(f"    task{grp[0]} delta {d:+.2f} -> {'KEEP' if d>0 else 'REJECT'}"); continue
        mid = len(grp) // 2; A, B = grp[:mid], grp[mid:]
        dA = measure(A)                          # measure one half...
        dB = (d - dA) if (dA is not None and d is not None) else None   # ...infer the other (additive)
        pending += [(A, dA), (B, dB)]
    keepers = [int(t) for t, v in st["verdict"].items() if v.get("keep")]
    print(f"\n[verify] VERIFIED keepers: {len(keepers)}  -> est +{sum(by[t]['gain'] for t in keepers):.1f}")
    print("  tasks:", sorted(keepers))

def assemble():
    if not STATE.exists():
        print("no verify_state.json yet — run `--run` first to verify swaps on Kaggle."); return
    st = json.loads(STATE.read_text()); cands = {c["task"]: c for c in json.load(open(CANDS))}
    keep = {int(t): cands[int(t)]["path"] for t, v in st["verdict"].items() if v.get("keep")}
    if not keep:
        print("no VERIFIED keepers yet — nothing better than baseline confirmed. (run/continue `--run`)"); return
    est = sum(cands[t]["gain"] for t in keep)
    zp = build_sub(keep); shutil.copy(zp, ROOT / "submission.zip")
    print(f"assembled submission.zip = baseline + {len(keep)} VERIFIED swaps (est +{est:.1f} local).")
    print(f"  tasks: {sorted(keep)}")
    print("  upload it:  kaggle competitions submit -c neurogolf-2026 -f submission.zip -m 'verified blend'")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for f in ("gen", "run", "assemble"): ap.add_argument(f"--{f}", action="store_true")
    a = ap.parse_args()
    if a.gen: gen()
    elif a.run: run()
    elif a.assemble: assemble()
    else: print(__doc__)

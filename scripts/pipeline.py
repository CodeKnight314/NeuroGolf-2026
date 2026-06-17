"""NeuroGolf end-to-end pipeline: PULL -> GEN -> VERIFY -> ASSEMBLE -> CANON-gate -> SUBMIT.

One command runs the whole flow. The thing that makes it safe is the CANON INVARIANT:

  canon/submission.zip   = the verified leaderboard-best build (never a regression)
  canon/canon.json       = {"score": <Kaggle-confirmed public score>, "tasks": [...swaps...], "ref": ...}
  ./submission.zip        ALWAYS MIRRORS canon  ->  it *is* the canon solution

A freshly-assembled build (baseline + verified swaps) becomes the NEW canon only after a
REAL Kaggle upload confirms its public score > the current canon score. If it doesn't beat
canon (or the upload fails), canon is left untouched and ./submission.zip is restored from
canon, and the live leaderboard is reset to canon. So `submission.zip` is *always* the
verified best -- never an unverified blend, never a regression. This is the fix for the
blind-blend -320 trap: nothing is canon until the hidden score proves it.

Each per-task swap is independently Kaggle-gated by the VERIFY step (additive group-testing,
resumable). The CANON gate is the final whole-build confirmation that the sum is real.

Usage:
  python scripts/pipeline.py                 # full run: pull, gen, verify, assemble, canon-gate + submit
  python scripts/pipeline.py --status        # report canon score + verify progress only (no uploads)
  python scripts/pipeline.py --no-pull       # skip the community-drop watcher (reuse cached sources)
  python scripts/pipeline.py --no-verify     # skip the long verify pass; gate the EXISTING verified keepers
  python scripts/pipeline.py --dry           # do everything EXCEPT the canon-gate upload (no new Kaggle writes)
"""
import sys, os, json, time, shutil, subprocess, pathlib, hashlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab"):
    _d = str(ROOT / _p)
    if _d not in sys.path:
        sys.path.insert(0, _d)
PY = sys.executable
import kaggle_verify_loop as V        # reuse submit_score / build_sub / _subs / _maxref / paths

CANON = ROOT / "canon"; CANON.mkdir(exist_ok=True)
CANON_ZIP = CANON / "submission.zip"
CANON_JSON = CANON / "canon.json"
ROOT_ZIP = ROOT / "submission.zip"
SIGF = ROOT / "candidates_sig.json"

# ---- canon helpers -------------------------------------------------------------
def load_canon():
    return json.loads(CANON_JSON.read_text()) if CANON_JSON.exists() else None

def save_canon(zip_path, score, tasks, ref):
    shutil.copy(zip_path, CANON_ZIP)
    CANON_JSON.write_text(json.dumps({"score": score, "tasks": sorted(tasks), "ref": ref}, indent=1))
    shutil.copy(CANON_ZIP, ROOT_ZIP)          # invariant: root == canon

def restore_root_from_canon():
    if CANON_ZIP.exists():
        shutil.copy(CANON_ZIP, ROOT_ZIP)
        print("  submission.zip restored to canon.")

def _md5(p):
    try: return hashlib.md5(pathlib.Path(p).read_bytes()).hexdigest()
    except Exception: return "missing"

def _same(a, b):
    return a.exists() and b.exists() and _md5(a) == _md5(b)

def sh(args):
    print(f"\n$ {' '.join(str(x) for x in args)}", flush=True)
    return subprocess.run([str(x) for x in args]).returncode

# ---- stale-candidate invalidation ----------------------------------------------
def invalidate_stale():
    """When a re-pull CHANGES the net previously chosen for a task, drop that task's stale
    verdict + any group-cache entry that touches it, so only changed candidates re-verify.

    SAFETY: only a task that EXISTS in the prior signature AND whose content hash changed is
    'stale'. A brand-new task (not in oldsig) is NOT stale -- it simply has no verdict yet.
    On the very first run (no signature file) nothing is stale: we just record signatures.
    This prevents the empty-oldsig => 'everything changed' => wipe-all-verdicts footgun."""
    if not V.CANDS.exists(): return
    cands = json.load(open(V.CANDS))
    newsig = {str(c["task"]): _md5(c["path"]) for c in cands}
    first_run = not SIGF.exists()
    oldsig = json.loads(SIGF.read_text()) if SIGF.exists() else {}
    SIGF.write_text(json.dumps(newsig, indent=1))
    if first_run:
        print(f"[stale] recorded signatures for {len(newsig)} candidates (first run; nothing invalidated)"); return
    changed = {t for t in newsig if t in oldsig and oldsig[t] != newsig[t]}   # KNOWN task whose net CHANGED
    if changed and V.STATE.exists():
        shutil.copy(V.STATE, ROOT / "verify_state.bak")                       # always keep a rollback
        st = json.loads(V.STATE.read_text())
        for t in list(st.get("verdict", {})):
            if t in changed: st["verdict"].pop(t)
        ch = {int(t) for t in changed if t.isdigit()}
        st["cache"] = {k: v for k, v in st.get("cache", {}).items()
                       if not (ch & {int(x) for x in k.split(",")})}
        V.STATE.write_text(json.dumps(st))
        print(f"[stale] {len(changed)} task(s) changed net -> re-verify: {sorted(int(t) for t in changed)}")

# ---- canon gate (the only thing that can promote a build) ----------------------
def keepers_from_state():
    if not V.STATE.exists(): return []
    st = json.loads(V.STATE.read_text())
    return sorted(int(t) for t, v in st.get("verdict", {}).items() if v.get("keep"))

def bootstrap_canon_if_missing():
    """First-ever canon = the pure baseline at its Kaggle-confirmed score. No upload (the
    baseline score is already anchored by VERIFY). Does NOT touch root submission.zip."""
    if load_canon() is not None: return load_canon()
    base = json.loads(V.STATE.read_text()).get("base") if V.STATE.exists() else None
    if base is None:
        print("[canon] no confirmed baseline score yet (run verify first) -> cannot bootstrap canon."); return None
    shutil.copy(V.build_sub({}), CANON_ZIP)
    CANON_JSON.write_text(json.dumps({"score": base, "tasks": [], "ref": None}, indent=1))
    print(f"[canon] bootstrapped canon @ {base} (pure baseline, no upload)")
    return load_canon()

def canon_gate(do_submit=True):
    canon = bootstrap_canon_if_missing()
    if canon is None: return
    keepers = keepers_from_state()

    if not keepers:
        print(f"[canon] no verified keepers; canon unchanged @ {canon['score']}.")
        restore_root_from_canon(); return

    if not ROOT_ZIP.exists():
        print("[canon] submission.zip missing -- run `--assemble` (or full pipeline) first."); return
    if _same(ROOT_ZIP, CANON_ZIP):
        print(f"[canon] assembled build == canon ({canon['score']}); nothing new to promote."); return

    tag = "canon " + hashlib.md5(",".join(map(str, keepers)).encode()).hexdigest()[:8] + f" n={len(keepers)}"
    if not do_submit:
        print(f"[canon][dry] would upload submission.zip ({len(keepers)} swaps) and gate vs canon {canon['score']}.")
        return

    print(f"[canon] confirming full {len(keepers)}-swap build on Kaggle (gate vs canon {canon['score']})...")
    score = V.submit_score(ROOT_ZIP, tag)
    if score is None:
        print("[canon] no score (quota/outage). Canon unchanged; restoring + resetting live to canon.")
        restore_root_from_canon(); V.submit_score(CANON_ZIP, "restore canon"); return
    if score > canon["score"]:
        save_canon(ROOT_ZIP, score, keepers, V._maxref())
        print(f"[canon] NEW CANON  {canon['score']} -> {score}  (+{score - canon['score']:.2f}).  submission.zip is the verified best.")
    else:
        print(f"[canon] build {score} <= canon {canon['score']}: NOT promoted.")
        restore_root_from_canon()
        print("  resetting live leaderboard back to canon...")
        V.submit_score(CANON_ZIP, "restore canon")

# ---- status --------------------------------------------------------------------
def status():
    canon = load_canon()
    print("=== NeuroGolf pipeline status ===")
    print("CANON :", f"{canon['score']}  ({len(canon['tasks'])} swaps over baseline)" if canon else "none yet")
    if V.STATE.exists():
        st = json.loads(V.STATE.read_text())
        keep = [t for t, v in st.get("verdict", {}).items() if v.get("keep")]
        rej = [t for t, v in st.get("verdict", {}).items() if not v.get("keep")]
        cands = json.load(open(V.CANDS)) if V.CANDS.exists() else []
        decided = {int(t) for t in keep} | {int(t) for t in rej}
        undec = [c["task"] for c in cands if c["task"] not in decided]
        by = {c["task"]: c for c in cands}
        est = sum(by[int(t)]["gain"] for t in keep if int(t) in by)
        print(f"VERIFY: baseline anchor {st.get('base')}")
        print(f"        keepers {len(keep)} (est +{est:.1f})   rejected {len(rej)}   undecided {len(undec)}")
        if undec: print(f"        undecided tasks: {sorted(undec)}")
    print("submission.zip == canon :", _same(ROOT_ZIP, CANON_ZIP))

# ---- main ----------------------------------------------------------------------
def main():
    args = set(sys.argv[1:])
    if "--status" in args: return status()
    if V.STATE.exists(): shutil.copy(V.STATE, ROOT / "verify_state.bak")   # rollback point before any mutation
    if "--no-pull" not in args:
        sh([PY, "blend_watcher.py"])                       # 1. PULL  community drops
    sh([PY, "kaggle_verify_loop.py", "--gen"])             # 2. GEN   local-cheaper-and-ready candidates
    invalidate_stale()                                     #    drop stale verdicts for changed candidates
    if "--no-verify" not in args:
        sh([PY, "kaggle_verify_loop.py", "--run"])         # 3. VERIFY each swap on the real hidden score (resumable)
    sh([PY, "kaggle_verify_loop.py", "--assemble"])        # 4. ASSEMBLE submission.zip = baseline + verified keepers
    canon_gate(do_submit="--dry" not in args)              # 5. CANON gate: promote only if Kaggle confirms improvement
    print("\n=== done ==="); status()

if __name__ == "__main__":
    main()

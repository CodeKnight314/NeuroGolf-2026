"""Reconcile local bookkeeping to the Kaggle-verified r3 anchor (6391.54).

run_verify_round's post-apply step crashed after the Kaggle anchor submission
(sub 53553571 = 6391.54) but before updating scoreboard/verified_base/zip/canon.
submission/ already holds the verified build (23 r3 keepers). This script syncs
local state to that build WITHOUT any new Kaggle submission.
"""
import sys, json, csv, zipfile, shutil, hashlib, pathlib, argparse

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
ANCHOR_SCORE = 6391.54
ANCHOR_REF = "kaggle sub 53553571 anchor-r3 2026-06-11"

vs = json.load(open(ROOT / "verify_state.json"))
verdict = vs["verdict"]
keep = sorted(int(k) for k, v in verdict.items() if v.get("keep"))
reject = sorted(int(k) for k, v in verdict.items() if not v.get("keep"))
cands = {x["task"]: x for x in json.load(open(ROOT / "tmp/verify_rounds/r3/candidates.json"))}

sb = {int(r["task"]): r for r in csv.DictReader(open(ROOT / "scoreboard.csv"))}
costs = {int(k): v for k, v in json.load(open(WORK / "costs.json")).items()}


def preview():
    print(f"KEEP {len(keep)}  REJECT {len(reject)}")
    print("\n-- scoreboard updates for keepers (verified r3 snapshot costs) --")
    for t in keep:
        c = cands.get(t)
        if not c:
            print(f"  task{t}: NO CANDIDATE (skip)"); continue
        old = sb[t]["cost"]
        print(f"  task{t}: scoreboard {old} -> {c['cost']} (pts {float(c['points']):.4f}) "
              f"[live costs.json={costs.get(t,{}).get('cost')}]")
    print("\n-- reject revert (costs.json -> scoreboard baseline so not re-pending) --")
    for t in reject:
        live = costs.get(t, {}).get("cost")
        base = float(sb[t]["cost"]) if sb[t]["cost"] else None
        flag = "" if (live is None or base is None or live >= base - 0.5) else "  <-- still cheaper, will revert"
        print(f"  task{t}: costs.json={live} baseline={base}{flag}")


def apply():
    # 1) scoreboard: keepers -> verified snapshot cost/points
    for t in keep:
        c = cands.get(t)
        if not c:
            continue
        sb[t]["cost"] = c["cost"]
        sb[t]["points"] = f"{float(c['points']):.4f}"
        sb[t]["ready"] = "True"
        sb[t]["error"] = ""
    with open(ROOT / "scoreboard.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "cost", "points", "ready", "error"])
        for n in sorted(sb):
            r = sb[n]
            w.writerow([n, r["cost"], r["points"], r.get("ready", "True"), r.get("error", "")])

    # 2) rejects: revert live costs.json to verified baseline (avoid re-pending wrong nets)
    for t in reject:
        base_cost = float(sb[t]["cost"]) if sb[t]["cost"] else None
        base_pts = float(sb[t]["points"]) if sb[t]["points"] else None
        if base_cost is not None:
            costs[t] = {"cost": base_cost, "points": base_pts, "tag": "canon"}
    json.dump({str(k): v for k, v in costs.items()}, open(WORK / "costs.json", "w"), indent=0)

    # 3) verified_base -> 6391.54 / r3
    json.dump({"score": ANCHOR_SCORE, "round": "r3"}, open(WORK / "verified_base.json", "w"))

    # 4) rebuild submission.zip from submission/ (the verified 6391.54 build)
    zp = ROOT / "submission.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((ROOT / "submission").glob("task*.onnx")):
            z.write(f, arcname=f.name)
    md5 = hashlib.md5(zp.read_bytes()).hexdigest()

    # 5) canon update
    canon_zip = ROOT / "canon" / "submission.zip"
    shutil.copy(zp, canon_zip)
    cj_path = ROOT / "canon" / "canon.json"
    cj = json.load(open(cj_path)) if cj_path.exists() else {}
    cj["score"] = ANCHOR_SCORE
    cj["ref"] = ANCHOR_REF + "; +23 r3 wall-keepers over r1 baseline"
    cj["zip_md5"] = md5
    json.dump(cj, open(cj_path, "w"), indent=1)
    print(f"reconciled: scoreboard {len(keep)} keepers, reverted {len(reject)} rejects, "
          f"verified_base+canon=6391.54, submission.zip md5={md5[:10]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    preview()
    if a.apply:
        print("\n=== APPLYING ===")
        apply()
    else:
        print("\n(dry run — re-run with --apply)")

"""Run one Kaggle verification round over pending work/best swaps.

Snapshot pending nets (immune to ongoing adoption), drive src/kaggle_verify_loop.py
(group-test + bisect, additive public score), then apply verdicts:
  KEEP  -> net merges into submission/ (verified baseline) + scoreboard.csv row updated
  REJECT-> work/best + costs.json revert to the verified baseline for that task

The new verified base is recorded WITHOUT a second upload when 0 tasks were rejected: the group
test already scored the exact merged content, so its cached score is reused (saves one Kaggle
submission per clean round). An anchor upload still runs only when some tasks were rejected (the
merged content then differs from every group we uploaded). verified_base.json gets score+zip_md5.

  python work/run_verify_round.py --round r1 [--safe-only|--walls-only] [--max-n 60]
                                  [--no-anchor] [--dry]
"""
import sys, os, json, csv, shutil, argparse, subprocess, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab", "work"):
    d = str(ROOT / _p)
    if d not in sys.path:
        sys.path.insert(0, d)

WORK = ROOT / "work"
WALLS = {18, 46, 66, 76, 96, 101, 133, 145, 157, 158, 205, 209, 219, 233, 255, 277, 285,
         319, 349, 361, 366, 396, 23, 34, 44, 71, 74, 77, 80, 86, 90, 118, 170, 208, 216,
         243, 264, 265, 271, 275, 280, 286, 363, 367, 383, 392, 54}
VBASE = WORK / "verified_base.json"


def read_scoreboard():
    out = {}
    for r in csv.DictReader(open(ROOT / "scoreboard.csv")):
        out[int(r["task"])] = r
    return out


def write_scoreboard(sb):
    with open(ROOT / "scoreboard.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "cost", "points", "ready", "error"])
        for n in sorted(sb):
            r = sb[n]
            w.writerow([n, r.get("cost", ""), r.get("points", ""),
                        r.get("ready", ""), r.get("error", "")])


def pending_swaps():
    sb = read_scoreboard()
    costs = {int(k): v for k, v in json.load(open(WORK / "costs.json")).items()}
    pend = []
    for n, v in sorted(costs.items()):
        if n not in sb or not sb[n]["cost"] or v.get("cost") is None:
            continue
        if v["cost"] < float(sb[n]["cost"]) - 0.5:
            pend.append({"task": n, "gain": round((v["points"] or 0) - float(sb[n]["points"]), 3),
                         "tag": v.get("tag", "?"), "cost": v["cost"], "points": v["points"]})
    return pend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", required=True)
    ap.add_argument("--safe-only", action="store_true")
    ap.add_argument("--walls-only", action="store_true")
    ap.add_argument("--exclude", default="", help="comma-separated task ids to leave pending")
    ap.add_argument("--only", default="", help="comma-separated task ids to restrict to")
    ap.add_argument("--max-n", type=int, default=80)
    ap.add_argument("--no-anchor", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    pend = pending_swaps()
    if a.safe_only:
        pend = [p for p in pend if p["task"] not in WALLS]
    if a.walls_only:
        pend = [p for p in pend if p["task"] in WALLS]
    if a.exclude:
        excl = {int(x) for x in a.exclude.split(",") if x.strip()}
        pend = [p for p in pend if p["task"] not in excl]
    if a.only:
        only = {int(x) for x in a.only.split(",") if x.strip()}
        pend = [p for p in pend if p["task"] in only]
    pend = sorted(pend, key=lambda p: -p["gain"])[: a.max_n]
    if not pend:
        print("nothing pending for this round")
        return
    print(f"round {a.round}: {len(pend)} swaps, est +{sum(p['gain'] for p in pend):.2f}")
    for p in pend:
        print(f"  task{p['task']:03d} +{p['gain']:5.2f} [{p['tag']}]"
              f"{' WALL' if p['task'] in WALLS else ''}")
    if a.dry:
        return

    rd = ROOT / "tmp" / "verify_rounds" / a.round
    rd.mkdir(parents=True, exist_ok=True)
    cands = []
    for p in pend:
        src = WORK / "best" / f"task{p['task']:03d}.onnx"
        dst = rd / f"task{p['task']:03d}.onnx"
        shutil.copy(src, dst)
        cands.append({"task": p["task"], "path": str(dst), "gain": p["gain"],
                      "cost": p["cost"], "points": p["points"], "tag": p["tag"]})
    json.dump(cands, open(ROOT / "candidates.json", "w"), indent=1)
    json.dump(cands, open(rd / "candidates.json", "w"), indent=1)

    base = json.load(open(VBASE))["score"] if VBASE.exists() else 6352.91
    json.dump({"base": base, "verdict": {}, "cache": {}}, open(ROOT / "verify_state.json", "w"))
    env = dict(os.environ, VFY_SALT=a.round)
    rc = subprocess.run([sys.executable, str(ROOT / "src" / "kaggle_verify_loop.py"), "--run"],
                        env=env).returncode
    st = json.loads((ROOT / "verify_state.json").read_text())
    shutil.copy(ROOT / "verify_state.json", rd / "verify_state.json")

    sb = read_scoreboard()
    costs = {int(k): v for k, v in json.load(open(WORK / "costs.json")).items()}
    kept, rejected, measured = [], [], 0.0
    for c in cands:
        v = st["verdict"].get(str(c["task"]))
        if v is None:
            continue  # unresolved (quota/outage) — stays pending for a later round
        if v.get("keep"):
            shutil.copy(rd / f"task{c['task']:03d}.onnx",
                        ROOT / "submission" / f"task{c['task']:03d}.onnx")
            sb[c["task"]]["cost"] = c["cost"]
            sb[c["task"]]["points"] = f"{c['points']:.4f}"
            kept.append(c["task"])
            d = v.get("delta")
            measured += d if isinstance(d, (int, float)) else c["gain"]
        else:
            import hashlib
            cur = WORK / "best" / f"task{c['task']:03d}.onnx"
            snap = rd / f"task{c['task']:03d}.onnx"
            same = (hashlib.md5(cur.read_bytes()).hexdigest()
                    == hashlib.md5(snap.read_bytes()).hexdigest())
            if same:  # only revert if no newer net replaced the rejected one meanwhile
                shutil.copy(ROOT / "submission" / f"task{c['task']:03d}.onnx", cur)
                costs[c["task"]] = {"cost": float(sb[c["task"]]["cost"]),
                                    "points": float(sb[c["task"]]["points"]), "tag": "canon"}
            rejected.append((c["task"], c["tag"]))
    write_scoreboard(sb)
    json.dump({str(k): v for k, v in costs.items()}, open(WORK / "costs.json", "w"), indent=0)
    if rejected:
        with open(WORK / "notes" / "kaggle_rejects.md", "a") as f:
            for n, tag in rejected:
                f.write(f"- task{n:03d} [{tag}] rejected by Kaggle round {a.round} "
                        f"(local-exact but hidden-set wrong)\n")
    print(f"\nround {a.round}: kept {len(kept)} {kept}; rejected {len(rejected)}")

    # anchor: record the exact new verified base. Build the merged baseline zip locally (free) and
    # promote it to submission.zip whenever anything was kept. For the anchor SCORE, prefer to REUSE
    # the group-test result: kaggle_verify_loop already submitted (and cached the delta of) the full
    # candidate group, so when 0 tasks were rejected the final merged content is byte-for-byte what
    # that submission scored -- a second "anchor" upload re-measures identical content and burns a
    # Kaggle submission for no new information. Only re-submit when the kept set was never scored as a
    # unit (some tasks rejected -> the merged content differs from every group we uploaded).
    if kept:
        import zipfile, hashlib as _hl
        zp = ROOT / "tmp" / f"anchor_{a.round}" / "submission.zip"   # Kaggle 400s non-submission.zip names
        zp.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted((ROOT / "submission").glob("task*.onnx")):
                z.write(f, arcname=f.name)
        kept_key = ",".join(map(str, sorted(kept)))
        cache = st.get("cache", {})
        reused = (st.get("base") is not None and cache.get(kept_key) is not None)
        if reused:                                   # exact merged content already scored on Kaggle
            s = round(st["base"] + cache[kept_key], 2)
            print(f"anchor score: {s} (reused group-test score for {sorted(kept)}; no extra upload)")
        elif not a.no_anchor:                        # final content never measured as a unit -> confirm it
            import kaggle_verify_loop as KVL
            os.environ["VFY_SALT"] = a.round
            s = KVL.submit_score(zp, f"anchor {a.round} (+{len(kept)} verified)")
            print(f"anchor score: {s}")
        else:
            s = round((st.get("base") or base) + measured, 2)
            print(f"anchor score: {s} (estimated, --no-anchor)")
        if s is not None:
            shutil.copy(zp, ROOT / "submission.zip")
            vb = {"score": s, "round": a.round, "zip_md5": _hl.md5(zp.read_bytes()).hexdigest()}
            if reused:
                vb["reused_group_score"] = True
            elif a.no_anchor:
                vb["estimated"] = True
            json.dump(vb, open(VBASE, "w"))


if __name__ == "__main__":
    main()

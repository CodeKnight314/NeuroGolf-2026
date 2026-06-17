"""Kaggle-validation gate for golf candidates — the ONLY trustworthy hidden-set test.

Our local scorer (train+test+arc-gen) over-reports: a FITTED golf net can be exact locally yet
fail Kaggle's public scoring set (proven 2026-06-06: conv-golf passed local at 6292.7 but scored
6206.28 on Kaggle, -73). So no fitted/golf candidate ships unless an actual Kaggle upload confirms
it RAISES the score. This tool is that gate.

Method: baseline = the current verified build (submission/). For a candidate set, build a swapped
submission (candidate nets replace their tasks in the baseline), upload as submission.zip, read the
public score back. A candidate batch is VALID only if score >= baseline + ~expected_local_gain.
Group-test: test all candidates in one upload; if the gain falls short, isolate per-candidate.

Usage:
  golf_kaggle_gate.py --baseline-score 6280.02 --candidates cand.json [--isolate]
  cand.json: [{"task":192,"spec":"/abs/path.json","gain":4.10}, ...]
The verdict file lists which candidates raised the score (keep) vs not (reject).
"""
import sys, os, json, time, csv, io, zipfile, shutil, argparse, subprocess, pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab"):
    _d = str(ROOT / _p)
    if _d not in sys.path:
        sys.path.insert(0, _d)
import onnx, compiler
KAGGLE=shutil.which("kaggle") or "kaggle"
COMP="neurogolf-2026"
BASE_SUB=ROOT/"submission"          # the current verified-good per-task nets
WORK=ROOT/"tmp"/"gate_work"; WORK.mkdir(parents=True,exist_ok=True)

def list_subs():
    out=subprocess.run([KAGGLE,"competitions","submissions","-c",COMP,"--csv"],
                       capture_output=True,text=True).stdout
    return list(csv.DictReader(io.StringIO(out)))

def max_ref():
    rows=list_subs()
    return max((int(r["ref"]) for r in rows), default=0)

def build_swapped(cands, out_zip):
    """copy baseline submission nets, replace each candidate task's net with its compiled spec, zip."""
    d=WORK/"sub"; shutil.rmtree(d,ignore_errors=True); d.mkdir()
    for f in BASE_SUB.glob("task*.onnx"): shutil.copy(f, d/f.name)
    for c in cands:
        model=compiler.compile_graph(json.load(open(c["spec"])))
        onnx.save(model, str(d/f"task{c['task']:03d}.onnx"))
    with zipfile.ZipFile(out_zip,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(d.glob("task*.onnx")): z.write(f, arcname=f.name)
    return out_zip

def submit_and_score(zip_path, msg, timeout=900):
    before=max_ref()
    subprocess.run([KAGGLE,"competitions","submit","-c",COMP,"-f",str(zip_path),"-m",msg],
                   capture_output=True,text=True)
    t0=time.time()
    while time.time()-t0<timeout:
        time.sleep(25)
        for r in list_subs():
            if int(r["ref"])>before and "COMPLETE" in r["status"] and r["publicScore"]:
                return float(r["publicScore"])
    return None

def validate(cands, baseline, isolate):
    # group test: all candidates in one upload
    zp=str(WORK/"submission.zip")          # MUST be named submission.zip
    build_swapped(cands, zp)
    exp=baseline+sum(c["gain"] for c in cands)
    score=submit_and_score(zp, f"gate batch n={len(cands)}")
    print(f"BATCH {[c['task'] for c in cands]}: baseline {baseline} + expected {sum(c['gain'] for c in cands):.2f} = {exp:.2f}  ->  Kaggle {score}", flush=True)
    verdicts={}
    if score is not None and score >= baseline + 0.5*sum(c["gain"] for c in cands) and score>=baseline-0.05:
        for c in cands: verdicts[c["task"]]={"valid":True,"note":"batch passed"}
        return verdicts
    if not isolate or len(cands)==1:
        for c in cands: verdicts[c["task"]]={"valid":(len(cands)==1 and score is not None and score>=baseline-0.05),
                                             "kaggle":score}
        return verdicts
    # isolate: one upload per candidate
    for c in cands:
        zp=str(WORK/"submission.zip"); build_swapped([c], zp)
        s=submit_and_score(zp, f"gate isolate task{c['task']}")
        ok = s is not None and s >= baseline - 0.05   # must not DROP the score
        verdicts[c["task"]]={"valid":bool(ok and s>baseline+0.3*c['gain']),"kaggle":s,"baseline":baseline}
        print(f"  isolate task{c['task']}: Kaggle {s}  (baseline {baseline}) -> {'VALID' if verdicts[c['task']]['valid'] else 'REJECT'}", flush=True)
    return verdicts

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--baseline-score",type=float,required=True)
    ap.add_argument("--candidates",required=True)
    ap.add_argument("--isolate",action="store_true")
    a=ap.parse_args()
    cands=json.load(open(a.candidates))
    v=validate(cands, a.baseline_score, a.isolate)
    json.dump(v, open(WORK/"verdicts.json","w"), indent=1)
    print("\nVERDICTS:", json.dumps(v))

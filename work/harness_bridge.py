"""Bridge: feed harness (nemotron) outputs into the shared gate, continuously.

The harness writes improvements to solved_onnx/taskNNN.onnx and harness/runs/
taskNNN/best_spec.json. This loop watches both, compiles specs, and routes every
new artifact through work/gate.py adopt (full byte-exact validation + strictly-
cheaper, atomic). The gate is the single arbiter shared by all lanes — that is
how agents "see" each other's wins: the next dossier/golf run starts from the
adopted frontier.

  python3 work/harness_bridge.py [--once] [--interval 60]
"""
import sys, json, time, glob, argparse, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab", "work"):
    d = str(ROOT / _p)
    if d not in sys.path:
        sys.path.insert(0, d)
import onnx       # noqa: E402
import compiler   # noqa: E402
import gate       # noqa: E402

STATE = ROOT / "work" / "bridge_state.json"


def _load_state():
    try:
        return json.load(open(STATE))
    except Exception:  # noqa: BLE001
        return {"seen": {}}


def sweep():
    st = _load_state()
    seen = st["seen"]
    adopted = []
    cands = []
    for fp in glob.glob(str(ROOT / "solved_onnx" / "task*.onnx")):
        cands.append((fp, "onnx"))
    for fp in glob.glob(str(ROOT / "harness" / "runs" / "task*" / "best_spec.json")):
        cands.append((fp, "spec"))
    for fp, kind in cands:
        p = pathlib.Path(fp)
        n = int("".join(c for c in p.name if c.isdigit()) or
                "".join(c for c in p.parent.name if c.isdigit()))
        mt = p.stat().st_mtime
        if seen.get(fp) == mt:
            continue
        seen[fp] = mt
        if n in gate.LOCAL_UNEVALUABLE:
            continue
        try:
            if kind == "spec":
                model = compiler.compile_graph(json.load(open(fp)))
                tmp = ROOT / "work" / "candidates" / f"task{n:03d}.nemotron-spec.onnx"
                onnx.save(model, str(tmp))
                src = tmp
            else:
                src = p
            v = gate.adopt(n, str(src), tag="nemotron")
            if v.get("adopted"):
                adopted.append((n, v.get("gain")))
                print(f"[bridge] ADOPTED task{n:03d} gain +{v.get('gain')} ({kind})", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[bridge] task{n:03d} {kind} error: {e}", flush=True)
    st["seen"] = seen
    json.dump(st, open(STATE, "w"))
    return adopted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=60)
    a = ap.parse_args()
    if a.once:
        sweep()
        return
    print("[bridge] watching solved_onnx/ + harness/runs/*/best_spec.json ...", flush=True)
    while True:
        try:
            sweep()
        except Exception as e:  # noqa: BLE001
            print(f"[bridge] sweep error: {e}", flush=True)
        time.sleep(a.interval)


if __name__ == "__main__":
    main()

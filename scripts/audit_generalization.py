"""Pre-submission generalization risk register.

The local scorer (train+test+arc-gen) over-reports vs Kaggle's private set because
some solutions match every PUBLIC example but encode a non-generalizing rule. This
tool flags, per solved task, the hidden-set risk so you know which local points to
distrust. Three signals (a task can carry several):

  WALL      - a task previously deemed a relational/object 'wall' (harness/walls.json)
              now 'solved'. A wrong rule that fits all public examples fails hidden.
              This is the dominant, UN-catchable-by-holdout failure mode.
  TRAINED   - a gradient-trained net (Relu/dense convs): fits the public distribution,
              no guarantee on out-of-distribution hidden grids.
  TIGHTCROP - the model can't produce output beyond row/col K (a baked/best_variant
              spatial crop); margin = K - arcgen_max. margin<=2 HIGH, <=4 MED. A hidden
              grid larger than K is silently truncated -> wrong.

Behavioral crop probe: feed a dense 30x30 input and measure the output's spatial
extent E (the model's ceiling); margin = E - arcgen_max. Robust + graph-agnostic
(catches baked golf crops the '+crop' src tag misses). Read-only; never writes.
"""
import csv, glob, json, math, os, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab"):
    _d = str(ROOT / _p)
    if _d not in sys.path:
        sys.path.insert(0, _d)
import numpy as np
import onnx, scorer, compiler

WALLS = set(json.load(open(ROOT / "harness" / "walls.json")).get("walls", []))


def arcgen_max(t):
    d = json.load(open(ROOT / "neurogolf-2026" / f"task{t:03d}.json"))
    mx = 0
    for ex in d.get("train", []) + d.get("test", []) + d.get("arc-gen", []):
        for g in (ex["input"], ex["output"]):
            if g:
                mx = max(mx, len(g), len(g[0]))
    return mx


def output_extent(model):
    """Max row/col index+1 with any nonzero output, on a dense 30x30 probe."""
    probe = np.zeros((1, 10, 30, 30), np.float32)
    # cycle colors so every cell carries distinct content (no accidental all-bg)
    for r in range(30):
        for c in range(30):
            probe[0, (r + c) % 10, r, c] = 1.0
    try:
        out = scorer.run_single_raw(model, probe) if hasattr(scorer, "run_single_raw") else None
    except Exception:
        out = None
    if out is None:
        # fall back: run via onnxruntime directly
        import onnxruntime as ort
        so = ort.SessionOptions(); so.log_severity_level = 4
        s = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
        out = s.run(None, {"input": probe})[0]
    pred = out > 0.0
    rows = np.any(pred, axis=(0, 1, 3)); cols = np.any(pred, axis=(0, 1, 2))
    rmax = int(np.max(np.where(rows))) + 1 if rows.any() else 0
    cmax = int(np.max(np.where(cols))) + 1 if cols.any() else 0
    return max(rmax, cmax)


def load(t):
    sp = ROOT / "solved_specs" / f"task{t:03d}.json"; op = ROOT / "solved_onnx" / f"task{t:03d}.onnx"
    if os.path.exists(sp):
        return compiler.compile_graph(json.load(open(sp)))
    return onnx.load(op)


def main():
    solved = {int(r["task"]): (float(r["points"]), r["src"])
              for r in csv.DictReader(open(ROOT / "scoreboard.csv")) if r["ready"] == "True"}
    rows = []
    for t in sorted(solved):
        pts, src = solved[t]
        flags = []
        if t in WALLS:
            flags.append("WALL")
        try:
            m = load(t)
            if any(n.op_type == "Relu" for n in m.graph.node):
                flags.append("TRAINED")
            am = arcgen_max(t)
            E = output_extent(m)
            margin = E - am
            if E < 30 and margin <= 4:
                flags.append(f"TIGHTCROP(K={E},margin={margin})")
        except Exception as e:
            flags.append(f"ERR:{type(e).__name__}")
        rows.append((t, pts, src, flags))

    risky = [r for r in rows if r[3] and not r[3][0].startswith("ERR")]
    wall_pts = sum(p for t, p, s, f in rows if "WALL" in f)
    trained_pts = sum(p for t, p, s, f in rows if any("TRAINED" in x for x in f))
    crop_pts = sum(p for t, p, s, f in rows if any("TIGHTCROP" in x for x in f))
    print(f"solved: {len(rows)}  |  flagged risky: {len(risky)}")
    print(f"points-at-risk by signal:  WALL {wall_pts:.0f}  TRAINED {trained_pts:.0f}  TIGHTCROP {crop_pts:.0f}")
    print(f"\n{'task':>4} {'pts':>5} {'src':>14}  flags")
    for t, p, s, f in sorted(rows, key=lambda x: -x[1] if x[3] else 1e9):
        if f:
            print(f"{t:>4} {p:>5.1f} {s:>14}  {', '.join(f)}")
    out_dir = ROOT / "tmp"; out_dir.mkdir(exist_ok=True)
    json.dump([{"task": t, "pts": p, "src": s, "flags": f} for t, p, s, f in rows],
              open(out_dir / "risk_register.json", "w"))


if __name__ == "__main__":
    main()

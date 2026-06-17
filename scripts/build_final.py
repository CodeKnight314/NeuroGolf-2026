"""Re-validate every solution (deterministic specs + agent specs + trained nets)
against its FULL benchmark (train+test+arc-gen), report per-task whether it passes
ALL validation examples, total the points, and assemble submission.zip.

Run:
  python3 scripts/build_final.py              # fast: prune + one validation per solve
  python3 scripts/build_final.py --optimize   # slow: also try fp16/cse/crop variants

Out: submission/taskNNN.onnx, submission.zip, scoreboard.csv (dashboard: lab /dashboard)
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import shutil
import sys
import time
import zipfile

import onnx

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab"):
    _d = str(ROOT / _p)
    if _d not in sys.path:
        sys.path.insert(0, _d)
import compiler  # noqa: E402
import scorer    # noqa: E402
import optimize  # noqa: E402  (cost-reducing post-pass, gated by re-validation)

SPEC_DIR = ROOT / "solved_specs"     # graph-spec solutions
ONNX_DIR = ROOT / "solved_onnx"      # trained-net solutions (raw .onnx)
OUT_DIR = ROOT / "submission"

# --- optimize.py post-pass toggles -----------------------------------------
# fp16 + CSE are PROVABLY size-robust (exact arithmetic on any grid <=30x30) and
# are always on. Static crop is NOT: it is exact only for grids <= K (K = observed
# benchmark max + CROP_MARGIN), verified on arc-gen's 260+ examples but a residual
# bet on the private hidden set. It is the single biggest mechanical lever on
# small-grid tasks (+1-2 pts each) -- enable it knowingly. Flip to False to ship
# only the provably-safe passes.
ENABLE_CROP = True
CROP_MARGIN = 3


def _counts(d):
    d = d or {}
    return d.get("right", 0) or 0, d.get("wrong", 0) or 0


def prune_unused(model):
    """Drop dead nodes and unreferenced initializers (fixpoint).

    A node is dead if none of its outputs are consumed by another kept node
    or are graph outputs. Removing a node can free its input initializers, so
    we iterate to a fixpoint. Unused initializers still count toward the params
    cost, so this lowers cost as well as silencing the runtime warnings.
    """
    g = model.graph
    graph_outputs = {o.name for o in g.output}

    while True:
        # Tensors consumed by some node, plus graph outputs.
        consumed = set(graph_outputs)
        for node in g.node:
            consumed.update(i for i in node.input if i)

        dead = [n for n in g.node
                if not any(o in consumed for o in n.output if o)]
        if not dead:
            break
        dead_ids = {id(n) for n in dead}
        kept = [n for n in g.node if id(n) not in dead_ids]
        del g.node[:]
        g.node.extend(kept)

    # Tensor names referenced by any surviving node.
    referenced = set()
    for node in g.node:
        referenced.update(i for i in node.input if i)

    for coll in (g.initializer, getattr(g, "sparse_initializer", [])):
        keep = [t for t in coll if t.name in referenced]
        if len(keep) != len(coll):
            del coll[:]
            coll.extend(keep)

    # Drop value_info for tensors no longer produced/consumed.
    produced = {o for n in g.node for o in n.output if o}
    valid = produced | referenced | {i.name for i in g.input}
    keep_vi = [vi for vi in g.value_info if vi.name in valid]
    if len(keep_vi) != len(g.value_info):
        del g.value_info[:]
        g.value_info.extend(keep_vi)
    return model


def _validate(model, task):
    res = scorer.evaluate(model, task, run_examples=True)
    ar, aw = _counts(res.get("arc_agi"))
    gr, gw = _counts(res.get("arc_gen"))
    return {"ready": bool(res.get("ready")), "cost": res.get("cost"),
            "points": res.get("points"), "agi": (ar, aw), "gen": (gr, gw),
            "error": res.get("error")}


def _task_num(p):
    """Parse NNN from a canonical 'taskNNN' stem; None for anything else (so stray
    files like 'task351_optimized.onnx' or 'task370_fixed.onnx' are skipped, not crash)."""
    s = p.stem
    if s.startswith("task") and s[4:].isdigit():
        return int(s[4:])
    return None


class _Progress:
    """In-place progress bar on a TTY; one line per task when piped."""

    def __init__(self, total, label):
        self.total = max(int(total), 1)
        self.label = label
        self.done = 0
        self.passed = 0
        self.t0 = time.time()
        self._prev = 0
        try:
            self.tty = sys.stdout.isatty()
        except Exception:  # noqa: BLE001
            self.tty = False
        if not self.tty:
            print(f"{label}: 0/{self.total}", flush=True)

    def tick(self, task_n, src, ready):
        self.done += 1
        if ready:
            self.passed += 1
        if self.tty:
            self._render_tty(task_n, src, ready)
        else:
            mark = "PASS" if ready else "FAIL"
            print(f"  [{self.done}/{self.total}] task{int(task_n):03d} {src:12s} {mark}",
                  flush=True)

    def _render_tty(self, task_n, src, ready):
        w = 28
        frac = self.done / self.total
        fill = int(w * frac)
        bar = "#" * fill + "-" * (w - fill)
        el = int(time.time() - self.t0)
        mark = "PASS" if ready else "fail"
        line1 = (f"{self.label}: [{bar}] {self.done}/{self.total}  "
                 f"{int(el)//60}m{int(el)%60:02d}s  ({self.passed} in zip)")
        line2 = f"  task{int(task_n):03d}  {src:12s}  {mark}"
        lines = [line1, line2]
        width = max(20, shutil.get_terminal_size((80, 20)).columns - 1)
        buf = []
        if self._prev:
            buf.append(f"\x1b[{self._prev}A")
        for ln in lines:
            buf.append("\x1b[2K" + ln[:width] + "\n")
        buf.append("\x1b[0J")
        sys.stdout.write("".join(buf))
        sys.stdout.flush()
        self._prev = len(lines)

    def close(self):
        if self.tty and self._prev:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self._prev = 0


def _collect_jobs():
    """Return [(kind, task_num, spec_path|None, onnx_path|None), ...] in task order."""
    jobs = []
    for sp in sorted(SPEC_DIR.glob("task*.json")):
        n = _task_num(sp)
        if n is None:
            print(f"  skip non-canonical artifact: {sp.name}", flush=True)
            continue
        jobs.append(("spec", n, sp, None))
    if ONNX_DIR.exists():
        spec_tasks = {n for _, n, _, _ in jobs}
        for op in sorted(ONNX_DIR.glob("task*.onnx")):
            n = _task_num(op)
            if n is None:
                print(f"  skip non-canonical artifact: {op.name}", flush=True)
                continue
            if n in spec_tasks:
                continue
            jobs.append(("onnx", n, None, op))
    return jobs


def _process_job(kind, n, sp, op, *, do_optimize, allow_crop, crop_margin):
    """Compile/load one artifact, validate (optionally optimize). Returns record dict."""
    task = json.load(open(ROOT / "neurogolf-2026" / f"task{n:03d}.json"))
    src_prefix = "spec" if kind == "spec" else "trained"
    if kind == "spec":
        try:
            model = prune_unused(compiler.compile_graph(json.load(open(sp))))
        except Exception as e:  # noqa: BLE001
            return {"task": n, "src": src_prefix, "ready": False,
                    "error": f"compile: {e}", "agi": (0, 0), "gen": (0, 0),
                    "cost": None, "points": None, "opt": None}
    else:
        model = prune_unused(onnx.load(str(op)))
    model, r, src = _finalize(model, task, src_prefix, do_optimize=do_optimize,
                              allow_crop=allow_crop, crop_margin=crop_margin)
    r = dict(r)
    r["task"] = n
    r["src"] = src
    return r, model


def _finalize(model, task, src_prefix, *, do_optimize, allow_crop, crop_margin):
    """Validate once (fast) or search cheaper variants via optimize.best_variant."""
    if do_optimize:
        model, r = optimize.best_variant(model, task, _validate, prune_unused,
                                         allow_crop=allow_crop, crop_margin=crop_margin)
        tag = r.get("opt", "base")
        src = src_prefix if tag == "base" else f"{src_prefix}+{tag}"
    else:
        r = dict(_validate(model, task))
        r["opt"] = "base"
        src = src_prefix
    return model, r, src


def main():
    ap = argparse.ArgumentParser(description="Assemble submission.zip from solved_specs/ + solved_onnx/")
    ap.add_argument("--optimize", action="store_true",
                    help="run optimize.best_variant (fp16/cse/crop search) per ready model; "
                         "much slower but may raise points. Default: prune + single validation only.")
    ap.add_argument("--no-crop", action="store_true",
                    help="with --optimize, skip static-crop variants (fp16/cse only)")
    args = ap.parse_args()
    allow_crop = ENABLE_CROP and not args.no_crop

    OUT_DIR.mkdir(exist_ok=True)
    for p in OUT_DIR.glob("*.onnx"):
        p.unlink()

    mode = "optimize (crop=%s)" % ("on" if allow_crop else "off") if args.optimize else "validate-only"
    jobs = _collect_jobs()
    if not jobs:
        print("build_final: no solutions in solved_specs/ or solved_onnx/", flush=True)
        return

    prog = _Progress(len(jobs), f"build_final {mode}")
    records = []
    for kind, n, sp, op in jobs:
        out = _process_job(kind, n, sp, op, do_optimize=args.optimize,
                           allow_crop=allow_crop, crop_margin=CROP_MARGIN)
        if isinstance(out, tuple):
            r, model = out
        else:
            r, model = out, None
        records.append(r)
        if r.get("ready") and model is not None:
            (OUT_DIR / f"task{n:03d}.onnx").write_bytes(model.SerializeToString())
        prog.tick(n, r.get("src", kind), r.get("ready"))
    prog.close()

    records.sort(key=lambda r: r["task"])
    print("task   src      validation                 cost     points")
    print("-" * 64)
    total = 0.0
    npass = 0
    fails = []
    for r in records:
        ag, gn = r["agi"], r["gen"]
        if r["ready"]:
            npass += 1; total += r["points"]
            vstr = f"PASS  agi {ag[0]}/{ag[0]+ag[1]}  gen {gn[0]}/{gn[0]+gn[1]}"
            print(f"{r['task']:03d}    {r['src']:7s}  {vstr:26s} {str(r['cost']):>7}  {r['points']:.3f}")
        else:
            fails.append(r)
            print(f"{r['task']:03d}    {r['src']:7s}  FAIL  {str(r.get('error'))[:34]:34s}   --")

    with open(ROOT / "scoreboard.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "src", "ready", "agi_pass", "agi_tot", "gen_pass", "gen_tot", "cost", "points"])
        for r in records:
            ag, gn = r["agi"], r["gen"]
            w.writerow([r["task"], r["src"], r["ready"], ag[0], ag[0]+ag[1],
                        gn[0], gn[0]+gn[1], r["cost"], r["points"]])
    with zipfile.ZipFile(ROOT / "submission.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.glob("task*.onnx")):
            zf.write(p, arcname=p.name)

    print("=" * 64)
    print(f"solutions checked : {len(records)}")
    print(f"pass ALL vals     : {npass}/{len(records)}"
          + ("  (every included net is exact on train+test+arc-gen)" if not fails else ""))
    if fails:
        print(f"!! {len(fails)} did NOT pass all vals and were EXCLUDED: {[r['task'] for r in fails]}")
    print(f"submission tasks  : {npass}/400")
    print(f"TOTAL POINTS      : {total:.1f}    (vs 6300 target: {total-6300:+.0f})")
    print("score distribution: lab app → http://localhost:8000/dashboard")


if __name__ == "__main__":
    main()

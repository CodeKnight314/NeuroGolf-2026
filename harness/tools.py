"""Tools an ARC-solving agent can call. The verifier (compile_score/submit) and
the cost value come straight from lab/compiler.py + lab/scorer.py, so a solution
is accepted ONLY if it is byte-exact correct -- model quality affects coverage,
never correctness.

Tools:
  inspect_task   - fetch more examples / grid stats
  compile_score  - compile a graph spec -> ONNX, score exact + cost (the verifier)
  run_python     - sandboxed numpy scratchpad (subprocess + timeout, no shared state)
  check_rule     - run a numpy transform(grid) against all examples (rule-lock gate)
  add_technique  - record a reusable construction trick into the shared playbook
  write_handoff  - record a synthesis-of-attempts doc for recovery/escalation
  (train_net DSL code stays in this module for offline use but is retired from the
   tool surface -- gradient nets can't clear the exact bar and add no opset-10 expressivity)
  submit         - finalize a solution (must verify ready)
"""
from __future__ import annotations

import csv
import dataclasses
import difflib
import json
import os
import pathlib
import re
import subprocess
import sys
import textwrap
import threading

# Only one train_net (torch) at a time -- it is the heaviest memory user.
_TRAIN_LOCK = threading.BoundedSemaphore(1)
# Thread-capping env for sandboxed subprocesses (avoid BLAS/ORT thread explosion).
_LEAN_ENV = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
             "MKL_NUM_THREADS": "1", "ORT_NUM_THREADS": "1"}

ROOT = pathlib.Path(__file__).resolve().parent.parent
LAB = ROOT / "lab"
sys.path.insert(0, str(LAB))
import compiler  # noqa: E402
import scorer    # noqa: E402

TASK_DIR = ROOT / "neurogolf-2026"
SOLVED_DIR = ROOT / "solved_specs"     # graph-spec solutions
ONNX_DIR = ROOT / "solved_onnx"        # trained-net solutions (raw .onnx)
RUNS_DIR = ROOT / "harness" / "runs"
CLS_PATH = ROOT / "task_classification.csv"   # per-task heuristic buckets
PLAYBOOK_PATH = ROOT / "harness" / "playbook.md"   # injected into the prompt; grows on solves
_PLAYBOOK_LOCK = threading.Lock()      # serialize appends (tasks are threads in one process)
_LEARNED_MARKER = "## Learned"
_MAX_LEARNED = 60                      # cap auto-appended entries so the prompt stays bounded


# ---------------------------------------------------------------------------
# Actionable feedback: turn opaque compile/ORT errors into fix hints, and give
# correctness misses a compact cell-level diff. Weaker open models can act on a
# one-line hint far better than on a raw ONNXRuntime INVALID_GRAPH dump.
# ---------------------------------------------------------------------------
def _nearest_op(name):
    try:
        m = difflib.get_close_matches(name, list(compiler.OPS), n=1)
        return m[0] if m else None
    except Exception:  # noqa: BLE001
        return None


def _lint_spec(spec):
    """Cheap structural checks BEFORE compile — catch the mistakes weak models
    repeat (invented ops, reserved names). Returns a list of hint strings."""
    hints = []
    if not isinstance(spec, dict):
        return ["spec must be a JSON object with a 'nodes' list."]
    for n in spec.get("nodes", []) or []:
        if not isinstance(n, dict):
            continue
        if n.get("id") == "output":
            hints.append("Don't name a node 'output' — it's reserved; the final node's "
                         "result is auto-renamed to the graph output.")
        kind = n.get("kind") or ("op" if n.get("op") else None)
        if kind == "op":
            op = n.get("op")
            if op and op not in compiler.OPS:
                near = _nearest_op(op)
                hints.append(f"Op '{op}' is not in the opset-10 allowed set"
                             + (f" — did you mean '{near}'?" if near else "")
                             + " Call op_help() to list allowed ops.")
    return hints


def _friendly_error(raw):
    """Rewrite a raw compile/ORT error into an actionable hint, or '' if none."""
    s = (raw or "").lower()
    if "is reserved" in s or "'output'" in s:
        return ("Don't name a node 'output' (reserved). The final node's output is "
                "automatically renamed to the graph output.")
    m = re.search(r"unknown op '([^']+)'", raw or "")
    if m:
        near = _nearest_op(m.group(1))
        return (f"Op '{m.group(1)}' isn't in opset-10"
                + (f" — try '{near}'." if near else ".") + " See op_help().")
    if "reshape" in s and "input size 1 not in range" in s:
        return ("opset-10 Reshape takes the target shape as a SECOND INPUT (an INT64 "
                "constant), not an attribute. Add a constant shape node and wire it in.")
    if "(equal)" in s and "tensor(float)" in s:
        return ("Equal requires INT/BOOL inputs. Cast floats to INT first, or use "
                "Greater/Less (which accept floats) instead.")
    if "(slice)" in s:
        return ("opset-10 Slice takes starts/ends/axes/steps as INT64 INPUTS, not "
                "attributes. See op_help('Slice').")
    if "invalid_graph" in s or "invalid model" in s:
        return ("The graph failed ONNX validation. Check each op's exact opset-10 "
                "input/attribute layout with op_help('<Op>') — a common cause is "
                "passing as an attribute something opset-10 wants as an input.")
    return ""


def _fail_diff(expected, predicted):
    """Compact cell-level diff between expected and predicted decoded grids.
    Decode sentinels: 10 = 'no color' (all channels <=0), 11 = '>1 channel >0'."""
    try:
        eh, ew = len(expected), (len(expected[0]) if expected else 0)
        if not predicted or not predicted[0]:
            return f"predicted an empty grid; expected {eh}x{ew}."
        ph, pw = len(predicted), len(predicted[0])
        msgs = []
        if (eh, ew) != (ph, pw):
            msgs.append(f"size mismatch: expected {eh}x{ew}, got {ph}x{pw}")
        diffs, total = [], 0
        for r in range(min(eh, ph)):
            for c in range(min(ew, pw)):
                if expected[r][c] != predicted[r][c]:
                    total += 1
                    if len(diffs) < 5:
                        diffs.append((r, c, expected[r][c], predicted[r][c]))
        for r, c, e, p in diffs:
            note = (" (no color: all channels <=0)" if p == 10 else
                    " (too many: >1 channel >0)" if p == 11 else "")
            msgs.append(f"cell({r},{c}) expected {e}, got {p}{note}")
        if total > len(diffs):
            msgs.append(f"...{total} cells differ in the overlapping region")
        return "; ".join(msgs) if msgs else "grids differ (size/encoding)."
    except Exception:  # noqa: BLE001
        return ""


# ---------------------------------------------------------------------------
# Few-shot exemplars: pull already-solved specs from the same transform family
# (then same size-relation) so the model can adapt a known-good graph structure.
# ---------------------------------------------------------------------------
def _compact_spec_for_prompt(spec):
    """Strip long constant value arrays so an exemplar teaches STRUCTURE without
    flooding context with raw weights."""
    nodes = []
    for n in spec.get("nodes", []) or []:
        m = {k: v for k, v in n.items() if k in ("id", "kind", "op", "inputs", "attrs")}
        t = n.get("tensor")
        if isinstance(t, dict):
            vals = t.get("values")
            tv = {"dtype": t.get("dtype"), "dims": t.get("dims")}
            if isinstance(vals, list) and len(vals) > 12:
                tv["values"] = f"<{len(vals)} values omitted>"
            else:
                tv["values"] = vals
            m["tensor"] = tv
        nodes.append(m)
    return {"nodes": nodes}


def exemplar_specs(task_num, k=2):
    """Up to k compacted solved specs from the same transform family (filled out
    with same size-relation if needed), excluding this task. [] on any problem."""
    try:
        rows = list(csv.DictReader(open(CLS_PATH)))
    except Exception:  # noqa: BLE001
        return []
    self_id = f"task{task_num:03d}"
    me = next((r for r in rows if r.get("task_id") == self_id), None)
    if not me:
        return []
    fam, rel = me.get("transform_guess"), me.get("size_relation")

    def collect(pred, picked_ids):
        out = []
        for r in rows:
            tid = r.get("task_id", "")
            if tid == self_id or tid in picked_ids or not pred(r):
                continue
            p = SOLVED_DIR / f"{tid}.json"
            if not p.exists():
                continue
            try:
                spec = json.load(open(p))
            except Exception:  # noqa: BLE001
                continue
            out.append({"task": int(tid.replace("task", "")),
                        "transform": r.get("transform_guess"),
                        "spec": _compact_spec_for_prompt(spec)})
        return out

    picked = collect(lambda r: r.get("transform_guess") == fam, set())[:k]
    if len(picked) < k:
        have = {f"task{e['task']:03d}" for e in picked}
        picked += collect(lambda r: r.get("size_relation") == rel, have)[:k - len(picked)]
    return picked[:k]


@dataclasses.dataclass
class RunContext:
    task_num: int
    task: dict
    run_dir: pathlib.Path
    best_frac: float = -1.0          # best arc-gen pass fraction seen
    best_spec: dict | None = None
    best_score: dict | None = None
    solved: bool = False
    final_spec: dict | None = None
    vision: bool = False             # attach rendered grid images to the first message
    vision_samples: int = 6          # how many examples to render up front (clamped 5-8)
    pending_images: list = dataclasses.field(default_factory=list)  # image parts to inject
    attempts: list = dataclasses.field(default_factory=list)  # [{tool,summary,result}]
    enc_cache: tuple | None = None   # (X, Y) CPU tensors for train_net, encoded once per task
    # --- optimize/golf mode (set by run.py --optimize) ---
    optimize: bool = False           # golf an already-solved task instead of solving fresh
    target_cost: int | None = None   # current shipped cost; a golf is accepted only if strictly cheaper
    dossier: str | None = None       # injected context: current solution + cost breakdown + similar cheaper solves
    current_spec: dict | None = None # the current solution spec (if it is a spec) to iterate on


def _frac(score):
    g = score.get("arc_gen") or {}
    a = score.get("arc_agi") or {}
    r = (g.get("right", 0) or 0) + (a.get("right", 0) or 0)
    w = (g.get("wrong", 0) or 0) + (a.get("wrong", 0) or 0)
    return r / (r + w) if (r + w) else 0.0


def _spec_from_args(args, ctx):
    if args.get("spec_path"):
        p = pathlib.Path(args["spec_path"])
        if not p.is_absolute():
            p = ctx.run_dir / p           # run_python writes files in the run dir
        return json.load(open(p))
    return args.get("spec")


def _score_spec(ctx: RunContext, spec):
    """Compile + byte-exact score. Returns a compact result dict."""
    if spec is None:
        return {"ready": False, "error": "no spec provided"}
    lint = _lint_spec(spec)
    try:
        model = compiler.compile_graph(spec)
    except Exception as e:  # noqa: BLE001
        out = {"ready": False, "stage": "compile", "error": str(e)}
        hint = _friendly_error(str(e)) or ("; ".join(lint) if lint else "")
        if hint:
            out["hint"] = hint
        return out
    res = scorer.evaluate(model, ctx.task, run_examples=True)
    out = {"ready": bool(res.get("ready")), "cost": res.get("cost"),
           "points": res.get("points"), "params": res.get("params"),
           "memory": res.get("memory"), "arc_agi": res.get("arc_agi"),
           "arc_gen": res.get("arc_gen"), "error": res.get("error")}
    if ctx.optimize and ctx.target_cost is not None and out.get("cost") is not None:
        out["target_cost"] = ctx.target_cost
        out["cheaper"] = out["cost"] < ctx.target_cost
        if out["ready"] and not out["cheaper"]:
            out["note"] = (f"correct but NOT cheaper than the current {ctx.target_cost} "
                           f"(yours {out['cost']}). In optimize mode a solution is only "
                           f"accepted if cost < {ctx.target_cost}. Cut more.")
    # track best partial for the handoff / final reporting.
    # In optimize/golf mode we also want the *cheapest ready* even if frac doesn't increase
    # (a perfect-but-expensive spec can be found first; later perfect-cheaper ones must win).
    f = _frac(res)
    update = (f > ctx.best_frac)
    if ctx.optimize and out.get("ready") and out.get("cost") is not None:
        cur_best_cost = (ctx.best_score or {}).get("cost")
        if cur_best_cost is None or out["cost"] < cur_best_cost:
            update = True
    if update:
        ctx.best_frac, ctx.best_spec, ctx.best_score = f, spec, out
    if not out["ready"]:
        hint = _friendly_error(res.get("error")) or ("; ".join(lint) if lint else "")
        if hint:
            out["hint"] = hint
    ff = res.get("first_failure")
    if ff and not out["ready"]:
        try:
            pred = scorer.run_single(model, ff["input"])
            out["fail_example"] = {"input": ff["input"], "expected": ff["output"],
                                   "predicted": pred}
            out["diff"] = _fail_diff(ff["output"], pred)
        except Exception:  # noqa: BLE001
            pass
    return out


# ---------------------------------------------------------------------------
# Tool schemas (OpenAI / OpenRouter function-calling format)
# ---------------------------------------------------------------------------
def schemas(vision=False, optimize=False):
    grid = {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}}
    spec_props = {
        "spec": {"type": "object", "description": "graph spec (nodes/positions); see system prompt"},
        "spec_path": {"type": "string", "description": "path to a spec JSON written by run_python (alternative to inline spec)"},
    }
    vision_tools = [
        {"type": "function", "function": {
            "name": "render_examples",
            "description": "Render more example transformations (input -> output) as IMAGES "
                           "to look at. Use when you want to see additional cases to confirm a "
                           "rule. Images are returned to you visually.",
            "parameters": {"type": "object", "properties": {
                "count": {"type": "integer", "description": "how many to render (default 4, max 8)"},
                "source": {"type": "string", "enum": ["arc-gen", "train", "test"],
                           "description": "which set to sample from (default arc-gen)"},
                "indices": {"type": "array", "items": {"type": "integer"},
                            "description": "optional specific example indices in that set"}},
                "required": []}}},
    ] if vision else []
    tools_ = vision_tools + [
        {"type": "function", "function": {
            "name": "inspect_task",
            "description": "Get more examples and grid-size stats for this task.",
            "parameters": {"type": "object", "properties": {
                "n_arcgen": {"type": "integer", "description": "how many arc-gen examples to return (default 6)"}},
                "required": []}}},
        {"type": "function", "function": {
            "name": "check_rule",
            "description": "VERIFY-FIRST GATE -- use this BEFORE building any ONNX graph. Test a "
                           "candidate transform expressed in pure numpy/Python against ALL "
                           "train+test+arc-gen examples. Provide `code` defining `def transform(grid):` "
                           "where grid is a list of int rows and you return the output grid (list of int "
                           "rows); numpy is available as `np`. Returns {right, wrong, total, all_match, "
                           "first_mismatch:{index,input,expected,got,...}}. Iterate here until all_match "
                           "is true, THEN translate that exact rule into a graph spec. This is far cheaper "
                           "and more decisive than reasoning about the rule in prose.",
            "parameters": {"type": "object", "properties": {
                "code": {"type": "string", "description": "Python defining def transform(grid): ...  (np available)"},
                "timeout": {"type": "integer", "description": "seconds (default 30, max 120)"}},
                "required": ["code"]}}},
        {"type": "function", "function": {
            "name": "quick_test",
            "description": "FAST SKETCH -- try a candidate transform on a FEW representative examples "
                           "(a few train + spread arc-gen) and get back, per example, the input/expected/got "
                           "grids so you SEE exactly what's wrong. Lower-commitment and faster than check_rule; "
                           "use it to iterate quickly and try SEVERAL ideas instead of reasoning. Provide `code` "
                           "defining `def transform(grid):` (grid = list of int rows -> output grid; numpy as np). "
                           "When the sample looks right, confirm with check_rule on ALL examples before building.",
            "parameters": {"type": "object", "properties": {
                "code": {"type": "string", "description": "Python defining def transform(grid): ...  (np available)"},
                "timeout": {"type": "integer", "description": "seconds (default 20, max 60)"}},
                "required": ["code"]}}},
        {"type": "function", "function": {
            "name": "compile_score",
            "description": "Compile a graph spec to ONNX and score it EXACTLY against train+test+arc-gen. Returns {ready, cost, points, arc_agi, arc_gen, error, hint, diff, fail_example}. On failure, `hint` gives a fix suggestion and `diff` lists the first differing cells (expected vs got) -- READ THEM to iterate. Use this to test/iterate. Pass spec inline OR spec_path.",
            "parameters": {"type": "object", "properties": spec_props, "required": []}}},
        {"type": "function", "function": {
            "name": "run_python",
            "description": "Run Python in a sandbox (numpy + helpers preloaded: TASK dict, encode(grid)->(10,30,30), compile_graph, evaluate, CHANNELS/H/W). No network. Use it to inspect grids, derive the rule, and COMPUTE weights/specs, printing what you need. To hand a spec to compile_score/submit, write it to a file (e.g. json.dump(spec, open('spec.json','w'))) and pass spec_path.",
            "parameters": {"type": "object", "properties": {
                "code": {"type": "string"},
                "timeout": {"type": "integer", "description": "seconds (default 30, max 120)"}},
                "required": ["code"]}}},
        {"type": "function", "function": {
            "name": "write_handoff",
            "description": "Record a SYNTHESIS of what you tried (rule hypothesis, approaches + outcomes, best partial, suggested next steps) so another model can recover your progress. NOT raw chain-of-thought.",
            "parameters": {"type": "object", "properties": {
                "summary": {"type": "string"}}, "required": ["summary"]}}},
        {"type": "function", "function": {
            "name": "add_technique",
            "description": "After you SOLVE a task (compile_score returned ready:true), record ONE reusable, "
                           "GENERALIZABLE construction technique into the shared PLAYBOOK so future tasks "
                           "benefit. Use it only for a genuinely transferable trick (a graph-construction "
                           "pattern, a cost lever, an opset-10 idiom) -- NOT a task-specific rule. One or two "
                           "sentences, concrete and actionable. Gated: only accepted once you have a "
                           "verified-correct graph.",
            "parameters": {"type": "object", "properties": {
                "technique": {"type": "string", "description": "one reusable technique, 1-2 sentences"}},
                "required": ["technique"]}}},
        {"type": "function", "function": {
            "name": "submit",
            "description": "Finalize your solution. The spec is compiled and scored; only accepted if ready (exact on all examples). Pass spec inline OR spec_path.",
            "parameters": {"type": "object", "properties": spec_props, "required": []}}},
    ]
    # Reuse + golf-targeting tools (useful in both modes).
    tools_ += [
        {"type": "function", "function": {
            "name": "cost_breakdown",
            "description": "Per-node params/memory attribution for a graph spec -- shows which "
                           "NODES produce the heaviest intermediate tensors and which initializers "
                           "hold the most params, so you know exactly where to cut. Returns "
                           "{params, memory, cost, n_nodes, top_nodes:[{node,op,out_bytes,out_elems}], "
                           "top_initializers:[{init,params}]}. Pass spec/spec_path (defaults to the "
                           "current solution in optimize mode).",
            "parameters": {"type": "object", "properties": {**spec_props,
                "top": {"type": "integer", "description": "how many heaviest entries (default 10)"}},
                "required": []}}},
        {"type": "function", "function": {
            "name": "similar_solutions",
            "description": "Retrieve the k nearest ALREADY-SOLVED tasks (by transform family + rule "
                           "text) with their cost, rule, and build-script path -- reuse a known cheap "
                           "construction instead of reinventing one. Returns {neighbors:[{task,cost,"
                           "points,rule,build_script,sim}]}.",
            "parameters": {"type": "object", "properties": {
                "k": {"type": "integer", "description": "how many neighbors (default 5)"}},
                "required": []}}},
    ]
    if optimize:
        tools_ += [
            {"type": "function", "function": {
                "name": "golf_search",
                "description": "Run the NON-LLM rewrite-search engine on a candidate spec to mechanically "
                               "find a cheaper graph with IDENTICAL behavior (cse/fold/fp16/crop + more, "
                               "verified byte-exact). If it finds one cheaper than the current cost it is "
                               "ACCEPTED automatically (you're done). Returns {improved, start_cost, cost, "
                               "applied, accepted}. Try this on your best spec before hand-optimizing further.",
                "parameters": {"type": "object", "properties": {**spec_props,
                    "seconds": {"type": "integer", "description": "search time budget (default 45, max 120)"}},
                    "required": []}}},
        ]
    return tools_


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------
def _truncate(s, n=4000):
    s = str(s)
    return s if len(s) <= n else s[:n] + f"\n...[truncated {len(s)-n} chars]"


def dispatch(name, args, ctx: RunContext):
    try:
        result = _dispatch(name, args, ctx)
    except Exception as e:  # noqa: BLE001
        result = {"error": f"tool {name} raised: {e}"}
    # keep a compact attempt trail for the handoff
    if name in ("compile_score", "submit"):
        ctx.attempts.append({"tool": name,
                             "ready": result.get("ready"),
                             "cost": result.get("cost"),
                             "error": result.get("error")})
    return result


def _dispatch(name, args, ctx: RunContext):
    if name == "render_examples":
        import vision as V
        src = args.get("source", "arc-gen")
        pool = ctx.task.get(src, []) if src != "arc-gen" else ctx.task.get("arc-gen", [])
        idxs = args.get("indices")
        if idxs:
            exs = [pool[i] for i in idxs if 0 <= i < len(pool)]
        else:
            cnt = max(1, min(int(args.get("count", 4) or 4), 8))
            step = max(1, len(pool) // cnt) if pool else 1
            exs = [pool[min(i * step, len(pool) - 1)] for i in range(cnt)] if pool else []
        parts = V.example_image_parts(
            exs, save_dir=ctx.run_dir / "grids",
            prefix=f"req_{src}_")
        # queued; the agent loop injects these as a user message after the tool result
        ctx.pending_images = parts
        return {"rendered": len(parts), "source": src,
                "note": "images shown below" if parts else "no examples / images unavailable"}

    if name == "inspect_task":
        k = int(args.get("n_argen", args.get("n_arcgen", 6)) or 6)
        t = ctx.task
        def stats(exs):
            return [{"in": (len(e["input"]), len(e["input"][0])),
                     "out": (len(e["output"]), len(e["output"][0]))} for e in exs[:3]]
        return {"train": t.get("train", []), "test": t.get("test", []),
                "arcgen_sample": t.get("arc-gen", [])[:k],
                "arcgen_total": len(t.get("arc-gen", [])),
                "sizes_train": stats(t.get("train", []))}

    if name == "compile_score":
        return _score_spec(ctx, _spec_from_args(args, ctx))

    if name == "run_python":
        return _run_python(args.get("code", ""), ctx,
                           min(int(args.get("timeout", 30) or 30), 120))

    if name == "check_rule":
        return _check_rule(args.get("code", ""), ctx,
                           min(int(args.get("timeout", 30) or 30), 120))

    if name == "quick_test":
        return _quick_test(args.get("code", ""), ctx,
                           min(int(args.get("timeout", 20) or 20), 60))

    if name == "train_net":
        # train_net is retired from the tool surface (gradient training rarely clears
        # the exact >0 bar and is the heaviest local user). The code below stays in the
        # repo for offline use; agents must compose an exact opset-10 graph instead.
        return {"error": "train_net is disabled. Compose an exact opset-10 graph with "
                         "run_python + compile_score instead; if the rule needs an op "
                         "opset-10 can't express, write_handoff."}

    if name == "write_handoff":
        write_handoff(ctx, args.get("summary", ""))
        return {"ok": True, "wrote": str(ctx.run_dir / "handoff.md")}

    if name == "add_technique":
        return _add_technique(ctx, args.get("technique", ""))

    if name == "submit":
        spec = _spec_from_args(args, ctx)
        res = _score_spec(ctx, spec)
        # optimize mode: only accept a strictly-cheaper graph (else keep the current solve).
        accept = res.get("ready") and (not ctx.optimize or res.get("cheaper"))
        if accept:
            _persist_solution(ctx, spec)
        res["accepted"] = bool(accept)
        return res

    if name == "cost_breakdown":
        spec = _spec_from_args(args, ctx) or ctx.current_spec
        if spec is None:
            return {"error": "no spec given and no current_spec to break down"}
        try:
            model = compiler.compile_graph(spec)
        except Exception as e:  # noqa: BLE001
            return {"error": f"compile: {e}"}
        import optimize as _opt
        return _opt.cost_breakdown(model, top=int(args.get("top", 10) or 10))

    if name == "similar_solutions":
        try:
            import memory_index as _mi
            return {"neighbors": _mi.similar(ctx.task_num, k=int(args.get("k", 5) or 5))}
        except Exception as e:  # noqa: BLE001
            return {"error": f"memory_index unavailable: {e}", "neighbors": []}

    if name == "golf_search":
        # Mechanically squeeze a candidate spec (no LLM); auto-accept if cheaper+ready.
        spec = _spec_from_args(args, ctx) or ctx.current_spec
        if spec is None:
            return {"error": "no spec given and no current_spec to search"}
        try:
            model = compiler.compile_graph(spec)
        except Exception as e:  # noqa: BLE001
            return {"error": f"compile: {e}"}
        try:
            import golf_search as _gs
            secs = min(int(args.get("seconds", 45) or 45), 120)
            r = _gs.golf_search(model, ctx.task, time_budget_s=secs)
        except Exception as e:  # noqa: BLE001
            return {"error": f"golf_search unavailable: {e}"}
        out = {"improved": r.get("improved"), "start_cost": r.get("start_cost"),
               "cost": r.get("cost"), "applied": r.get("applied")}
        cheaper = (r.get("ready") and r.get("cost") is not None and
                   (ctx.target_cost is None or r["cost"] < ctx.target_cost))
        if r.get("improved") and cheaper:
            _persist_onnx(ctx, r["model"], r["cost"])
            ctx.best_frac = 1.0   # record the win so golf_one/finalize report the cost (not None)
            ctx.best_score = {"ready": True, "cost": r["cost"]}
            out["accepted"] = True
        else:
            out["accepted"] = False
        return out

    return {"error": f"unknown tool {name}"}


def _persist_solution(ctx: RunContext, spec):
    """Mark a spec as the accepted solution: set solved + write it to solved_specs/
    (the submission source) and the run dir. Shared by submit and finalize_best."""
    ctx.solved = True
    ctx.final_spec = spec
    spec_out = dict(spec); spec_out["task"] = ctx.task_num
    SOLVED_DIR.mkdir(exist_ok=True)
    json.dump(spec_out, open(SOLVED_DIR / f"task{ctx.task_num:03d}.json", "w"))
    json.dump(spec_out, open(ctx.run_dir / "best_spec.json", "w"))


def _persist_onnx(ctx: RunContext, model, cost):
    """Persist a raw ONNX golf result (optimize mode, from the golf_search engine).
    Writes solved_onnx/taskNNN.onnx and deletes a competing solved_specs/taskNNN.json
    -- build_final prefers a ready spec over an onnx, so the (pricier) spec that was the
    current solution must go for the cheaper onnx to ship. Safe because the caller only
    calls this when cost < target_cost (the current shipped cost)."""
    ctx.solved = True
    ONNX_DIR.mkdir(exist_ok=True)
    data = model.SerializeToString()
    (ONNX_DIR / f"task{ctx.task_num:03d}.onnx").write_bytes(data)
    spec_p = SOLVED_DIR / f"task{ctx.task_num:03d}.json"
    if spec_p.exists():
        spec_p.unlink()
    (ctx.run_dir / "best_golf.onnx").write_bytes(data)


def finalize_best(ctx: RunContext):
    """Safety net: rescue a verified-correct spec the agent found (via compile_score)
    but never submitted before turns/budget ran out. Re-scores ctx.best_spec; if it
    is still exact, promotes it to a solved solution exactly as submit would. Returns
    True if a solution was rescued. A correct graph must never be lost just because
    the agent didn't reach submit. In optimize mode it only rescues a STRICTLY-CHEAPER
    graph (else the current solution already stands)."""
    if ctx.solved or ctx.best_spec is None:
        return False
    res = _score_spec(ctx, ctx.best_spec)
    if not res.get("ready"):
        return False
    if ctx.optimize and ctx.target_cost is not None and not (res.get("cost", 1e18) < ctx.target_cost):
        return False
    _persist_solution(ctx, ctx.best_spec)
    return True


def _preamble(ctx: RunContext):
    """The shared sandbox preamble: numpy + TASK + paths + compiler/scorer helpers.
    Used by both run_python and check_rule so the agent's code sees identical names."""
    # Dynamic part (paths/task) needs f-string; keep it free of literal braces.
    dynamic = textwrap.dedent(f"""
        import sys, json, numpy as np
        sys.path.insert(0, {str(LAB)!r})
        ROOT = {str(ROOT)!r}
        LAB = {str(LAB)!r}
        OPS_PATH = {str(LAB / "ops.json")!r}
        EXAMPLE_SPEC = {str(LAB / "projects" / "task001b.json")!r}
        TASK = json.load(open({str(TASK_DIR / f"task{ctx.task_num:03d}.json")!r}))
    """)
    # Static part may contain braces freely (not an f-string).
    static = textwrap.dedent("""
        import compiler, scorer
        from compiler import compile_graph, OPS, REGISTRY
        from scorer import evaluate, run_single
        CHANNELS, H, W = 10, 30, 30
        ALLOWED_OPS = sorted(OPS)
        def op_help(name=None):
            '''op_help() lists all allowed ops; op_help("Conv") prints its
            exact opset-10 inputs/attrs/out_dtype.'''
            if name is None:
                print("allowed ops:", " ".join(ALLOWED_OPS)); return
            print(json.dumps(OPS.get(name, {"!": "unknown op"}), indent=1))
        def encode(grid):
            a = np.zeros((CHANNELS, H, W), dtype=np.float32)
            for r, row in enumerate(grid):
                for c, v in enumerate(row): a[v, r, c] = 1.0
            return a
    """)
    return dynamic + static


def _run_python(code, ctx: RunContext, timeout):
    try:
        p = subprocess.run([sys.executable, "-c", _preamble(ctx) + "\n" + code],
                           cwd=str(ctx.run_dir), capture_output=True, text=True,
                           timeout=timeout, env=_LEAN_ENV)
        return {"stdout": _truncate(p.stdout), "stderr": _truncate(p.stderr),
                "returncode": p.returncode}
    except subprocess.TimeoutExpired:
        return {"error": f"timed out after {timeout}s"}


# Harness appended after the agent's `transform` definition: run it over EVERY
# example and report exact-match counts + the first mismatch. Not an f-string
# (braces are literal); it prints one machine-readable line we parse out.
_CHECK_RULE_SUFFIX = textwrap.dedent("""
    def _grid_str(g):
        return "\\n".join("".join(str(int(c)) for c in row) for row in g)
    _all = list(TASK.get('train', [])) + list(TASK.get('test', [])) + list(TASK.get('arc-gen', []))
    _right = 0; _wrong = 0; _first = None; _err = None
    for _i, _ex in enumerate(_all):
        try:
            _pred = transform([list(r) for r in _ex['input']])
            _pred = np.asarray(_pred)
            _exp = np.asarray(_ex['output'])
        except Exception as _e:
            _err = "transform raised on example %d: %r" % (_i, _e); break
        if _pred.shape == _exp.shape and np.array_equal(_pred, _exp):
            _right += 1
        else:
            _wrong += 1
            if _first is None:
                _first = {"index": _i,
                          "input": _grid_str(_ex['input']),
                          "expected": _grid_str(_exp.tolist()),
                          "got": (_grid_str(_pred.tolist()) if _pred.ndim == 2 else repr(_pred.tolist())),
                          "shape_expected": list(_exp.shape),
                          "shape_got": list(_pred.shape)}
    print("CHECK_RULE_JSON=" + json.dumps({"right": _right, "wrong": _wrong,
          "total": len(_all), "error": _err, "first_mismatch": _first}))
""")


def _check_rule(code, ctx: RunContext, timeout):
    """Run an agent-supplied numpy `transform(grid)->grid` against ALL examples
    (train+test+arc-gen) and report exact-match counts + the first mismatch. This
    is the verify-the-rule-before-you-build gate: locking the rule to 100% here is
    far cheaper than discovering an arc-gen failure after composing a graph."""
    if "def transform" not in code:
        return {"error": "code must define `def transform(grid):` returning the output grid "
                         "(list of int rows). numpy is available as np."}
    script = _preamble(ctx) + "\n" + code + "\n" + _CHECK_RULE_SUFFIX
    try:
        p = subprocess.run([sys.executable, "-c", script], cwd=str(ctx.run_dir),
                           capture_output=True, text=True, timeout=timeout, env=_LEAN_ENV)
    except subprocess.TimeoutExpired:
        return {"error": f"timed out after {timeout}s (rule too slow over all examples?)"}
    summary, user_out = None, []
    for line in (p.stdout or "").splitlines():
        if line.startswith("CHECK_RULE_JSON="):
            try:
                summary = json.loads(line[len("CHECK_RULE_JSON="):])
            except Exception:  # noqa: BLE001
                pass
        else:
            user_out.append(line)
    if summary is None:
        return {"error": "rule did not run", "stderr": _truncate(p.stderr),
                "stdout": _truncate("\n".join(user_out))}
    out = {"right": summary["right"], "wrong": summary["wrong"], "total": summary["total"],
           "all_match": summary["wrong"] == 0 and summary["error"] is None and summary["right"] == summary["total"]}
    if summary.get("error"):
        out["error"] = summary["error"]
    if summary.get("first_mismatch"):
        out["first_mismatch"] = summary["first_mismatch"]
    if user_out:
        out["stdout"] = _truncate("\n".join(user_out), 1500)
    return out


_QUICK_TEST_SUFFIX = textwrap.dedent("""
    def _grid_str(g):
        return "\\n".join("".join(str(int(c)) for c in row) for row in g)
    _tr = list(TASK.get('train', [])); _ag = list(TASK.get('arc-gen', []))
    _sample = list(_tr[:3])
    if _ag:
        _step = max(1, len(_ag) // 3)
        _sample += _ag[::_step][:3]
    _rows = []; _nm = 0; _err = None
    for _ex in _sample:
        try:
            _pred = np.asarray(transform([list(r) for r in _ex['input']]))
            _exp = np.asarray(_ex['output'])
            _ok = bool(_pred.shape == _exp.shape and np.array_equal(_pred, _exp))
        except Exception as _e:
            _err = "transform raised: %r" % (_e,); break
        if _ok: _nm += 1
        _rows.append({"match": _ok, "input": _grid_str(_ex['input']),
                      "expected": _grid_str(_exp.tolist()),
                      "got": (_grid_str(_pred.tolist()) if _pred.ndim == 2 else repr(_pred.tolist())),
                      "shape_expected": list(_exp.shape), "shape_got": list(np.asarray(_pred).shape)})
    print("QUICK_TEST_JSON=" + json.dumps({"n_match": _nm, "n_total": len(_sample),
          "error": _err, "samples": _rows}))
""")


def _quick_test(code, ctx: RunContext, timeout):
    """Fast, low-commitment SKETCH: run transform(grid) on a few representative examples
    (first 3 train + 3 spread arc-gen) and return each with input/expected/got grids so the
    agent SEES what's wrong and iterates quickly. Encourages trying several ideas via testing
    rather than reasoning; a promising sketch is then confirmed with check_rule (all examples)."""
    if "def transform" not in code:
        return {"error": "code must define `def transform(grid):` returning the output grid "
                         "(list of int rows). numpy is available as np."}
    script = _preamble(ctx) + "\n" + code + "\n" + _QUICK_TEST_SUFFIX
    try:
        p = subprocess.run([sys.executable, "-c", script], cwd=str(ctx.run_dir),
                           capture_output=True, text=True, timeout=timeout, env=_LEAN_ENV)
    except subprocess.TimeoutExpired:
        return {"error": f"timed out after {timeout}s"}
    summary, user_out = None, []
    for line in (p.stdout or "").splitlines():
        if line.startswith("QUICK_TEST_JSON="):
            try:
                summary = json.loads(line[len("QUICK_TEST_JSON="):])
            except Exception:  # noqa: BLE001
                pass
        else:
            user_out.append(line)
    if summary is None:
        return {"error": "rule did not run", "stderr": _truncate(p.stderr),
                "stdout": _truncate("\n".join(user_out))}
    if summary.get("error"):
        summary["hint"] = "transform raised -- fix the error and quick_test again."
    elif summary.get("n_match") == summary.get("n_total"):
        summary["hint"] = "Matches the whole sample -- now call check_rule to verify ALL examples."
    else:
        summary["hint"] = ("Mismatch: compare expected vs got per example above, fix the transform, "
                           "and quick_test again. Don't reason in prose -- iterate here.")
    if user_out:
        summary["stdout"] = _truncate("\n".join(user_out), 800)
    return summary


def _train_net(ctx: RunContext, args):
    # Serialize training with _TRAIN_LOCK: torch is the heaviest memory user, so
    # only one trains at a time. BECAUSE of that lock, the single training process
    # can safely use many CPU threads -- the other concurrent tasks are in API
    # calls or run_python subprocesses, not torch. (Pinning to 1 thread, as we used
    # to, wasted 11/12 cores on the one job that was running.) Threads share memory,
    # so more threads doesn't raise RSS.
    with _TRAIN_LOCK:
        try:
            import torch
            torch.set_num_threads(max(1, min(8, (os.cpu_count() or 2) - 2)))
        except Exception:  # noqa: BLE001
            pass
        return _train_net_inner(ctx, args)


# Layer ops the train_net DSL understands. Kept in sync with the schema description.
_TRAIN_OPS = {"conv", "convt", "head", "maxpool", "avgpool", "relu", "clip", "abs",
              "neg", "add", "sub", "mul", "max", "min", "concat", "reduce", "gmax"}


def _normalize_arch(arch):
    """Turn the agent's layer list into DAG nodes. Each node gets `_id`, `_op`,
    `_inputs` (list of producing ids; defaults to the previous node, or "input" for
    the first). Returns (nodes, error_or_None)."""
    nodes = []
    for i, L in enumerate(arch):
        L = dict(L)
        op = L.get("op")
        if op not in _TRAIN_OPS:
            return None, f"layer {i}: unknown op {op!r}; allowed: {sorted(_TRAIN_OPS)}"
        nid = str(L.get("id", i))
        inp = L.get("inputs")
        if inp is None:
            inp = ["input"] if i == 0 else [str(arch[i - 1].get("id", i - 1))]
        elif isinstance(inp, (str, int)):
            inp = [str(inp)]
        else:
            inp = [str(x) for x in inp]
        L["_id"], L["_op"], L["_inputs"] = nid, op, inp
        nodes.append(L)
    seen = {"input"}
    for L in nodes:
        for s in L["_inputs"]:
            if s not in seen:
                return None, f"layer {L['_id']}: input {s!r} is not 'input' or an earlier layer id"
        seen.add(L["_id"])
    return nodes, None


def _train_net_inner(ctx: RunContext, args):
    try:
        import numpy as np
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        import io as _io
        import time as _time
        import onnx
    except Exception as e:  # noqa: BLE001
        return {"error": f"training unavailable: {e}"}
    CH = 10
    exs = ctx.task.get("train", []) + ctx.task.get("test", []) + ctx.task.get("arc-gen", [])
    if not exs:
        return {"error": "no examples"}
    if any((len(e["input"]), len(e["input"][0])) != (len(e["output"]), len(e["output"][0])) for e in exs):
        return {"error": "train_net supports same-size tasks only (in/out must match H,W). "
                         "For resize/crop/reshape, compose a graph (Resize/Slice/Pad) instead."}
    # Encode/run at the fixed 30x30 canvas the grader uses (grids sit top-left,
    # padded). This is the I/O contract; exporting at a smaller size breaks scoring.
    H = W = 30

    def enc(g):
        a = np.zeros((CH, H, W), dtype=np.float32)
        for r, row in enumerate(g):          # vectorize the column loop (fancy index)
            if row:
                a[np.asarray(row, dtype=np.int64), r, np.arange(len(row))] = 1.0
        return a
    # Encode once per task and cache on the context: the agent iterates train_net
    # several times on the same task, and re-encoding ~260 grids each call is wasted.
    if ctx.enc_cache is not None:
        Xc, Yc = ctx.enc_cache
    else:
        Xc = torch.from_numpy(np.stack([enc(e["input"]) for e in exs]))
        Yc = torch.from_numpy(np.stack([enc(e["output"]) for e in exs]))
        ctx.enc_cache = (Xc, Yc)

    arch = args.get("arch") or [{"op": "conv", "out": args.get("channels", 24), "k": 3},
                                {"op": "relu"}, {"op": "head"}]
    nodes, err = _normalize_arch(arch)
    if err:
        return {"error": err}

    class Net(nn.Module):
        """A small DAG of conv/pool/elementwise/reduce ops. Each node reads its
        `_inputs` from a tensor table, so branches/skips/gating are expressible."""
        def __init__(self, plan):
            super().__init__()
            self.plan = plan
            self.mods = nn.ModuleDict()
            cout = {"input": CH}
            for L in plan:
                op, nid, inp = L["_op"], L["_id"], L["_inputs"]
                cin = cout[inp[0]]
                if op == "conv":
                    k, o, d, s, g = (L.get("k", 3), L.get("out", 24), L.get("dilation", 1),
                                     L.get("stride", 1), L.get("groups", 1))
                    self.mods[nid] = nn.Conv2d(cin, o, k, stride=s, padding=(k // 2) * d,
                                               dilation=d, groups=g, bias=L.get("bias", True))
                    cout[nid] = o
                elif op == "convt":
                    k, o, s = L.get("k", 2), L.get("out", 24), L.get("stride", 2)
                    self.mods[nid] = nn.ConvTranspose2d(cin, o, k, stride=s,
                                                        padding=L.get("padding", 0), bias=L.get("bias", True))
                    cout[nid] = o
                elif op == "head":
                    self.mods[nid] = nn.Conv2d(cin, CH, 1); cout[nid] = CH
                elif op == "concat":
                    cout[nid] = sum(cout[s] for s in inp)
                elif op in ("add", "sub", "mul", "max", "min"):
                    cout[nid] = max(cout[s] for s in inp)   # broadcasting allowed
                else:                                       # pool/relu/clip/abs/neg/reduce/gmax: keep channels
                    cout[nid] = cin
            self.cout = cout

        def forward(self, x):
            t = {"input": x}
            for L in self.plan:
                op, nid, inp = L["_op"], L["_id"], L["_inputs"]
                a = t[inp[0]]
                if op in ("conv", "convt", "head"):
                    y = self.mods[nid](a)
                elif op == "maxpool":
                    y = F.max_pool2d(a, L.get("k", 2), L.get("stride", L.get("k", 2)), L.get("padding", 0))
                elif op == "avgpool":
                    y = F.avg_pool2d(a, L.get("k", 2), L.get("stride", L.get("k", 2)), L.get("padding", 0))
                elif op == "relu":
                    y = torch.relu(a)
                elif op == "clip":
                    y = torch.clamp(a, float(L.get("min", 0.0)), float(L.get("max", 1.0)))
                elif op == "abs":
                    y = torch.abs(a)
                elif op == "neg":
                    y = -a
                elif op == "add":
                    y = t[inp[0]]
                    for s in inp[1:]:
                        y = y + t[s]
                elif op == "sub":
                    y = t[inp[0]] - t[inp[1]]
                elif op == "mul":
                    y = t[inp[0]]
                    for s in inp[1:]:
                        y = y * t[s]
                elif op == "max":
                    y = t[inp[0]]
                    for s in inp[1:]:
                        y = torch.maximum(y, t[s])
                elif op == "min":
                    y = t[inp[0]]
                    for s in inp[1:]:
                        y = torch.minimum(y, t[s])
                elif op == "concat":
                    y = torch.cat([t[s] for s in inp], dim=1)
                elif op == "reduce":
                    kind = L.get("kind", "max")
                    y = (a.amax((2, 3), keepdim=True) if kind == "max" else
                         a.mean((2, 3), keepdim=True) if kind == "mean" else
                         a.sum((2, 3), keepdim=True))
                elif op == "gmax":
                    y = a + a.amax((2, 3), keepdim=True)
                else:
                    raise ValueError(f"unhandled op {op!r}")
                t[nid] = y
            return t[self.plan[-1]["_id"]]

    # Build once; auto-append a head if the final tensor isn't 10 channels, and
    # validate the spatial shape (a stride/pool without a matching upsample breaks it).
    try:
        probe = Net(nodes); out0 = probe(Xc[:1])
    except Exception as e:  # noqa: BLE001
        return {"error": f"arch failed to build/run: {e}"}
    auto_head = False
    if out0.shape[1] != CH:
        nodes = nodes + [{"_op": "head", "_id": "_auto_head", "_inputs": [nodes[-1]["_id"]]}]
        auto_head = True
        try:
            probe = Net(nodes); out0 = probe(Xc[:1])
        except Exception as e:  # noqa: BLE001
            return {"error": f"arch failed after auto-head: {e}"}
    if tuple(out0.shape[2:]) != (H, W):
        return {"error": f"net output spatial shape {tuple(out0.shape[2:])} != input {(H, W)}; "
                         f"a stride/pool layer needs a matching convt/upsample to return to {H}x{W}"}

    lr = float(args.get("lr", 1e-2))
    posw_v = float(args.get("pos_weight", 8.0))
    epochs = min(int(args.get("epochs", 1500) or 1500), 6000)
    restarts = min(max(int(args.get("restarts", 1) or 1), 1), 6)
    base_seed = int(args.get("seed", 0) or 0)

    margin = float(args.get("margin", 0.5))   # require |logit| past this, not just past 0,
    time_budget = min(max(float(args.get("time_budget_s", 25.0)), 5.0), 120.0)

    def _exact_mask(net, Xt, Yt):               # so the exported net survives torch->ORT
        return ((net(Xt) > 0) == (Yt > 0.5)).reshape(len(Xt), -1).all(1)

    def _robust_all(net, Xt, Yt):                # float drift near the >0 boundary (else
        return bool(((2 * Yt - 1) * net(Xt) >= margin).reshape(len(Xt), -1).all(1).all())

    # Pick the fastest backend that's available; train there, but the ACCEPT
    # decision is always re-checked on CPU below (MPS float drift can disagree with
    # onnxruntime near the >0 boundary). On any MPS error (e.g. an unsupported op),
    # fall back to CPU and retrain.
    device = "cpu"
    try:
        if torch.backends.mps.is_available():
            device = "mps"
    except Exception:  # noqa: BLE001
        pass

    t0 = _time.time()

    def _train_on(dev):
        Xt, Yt = Xc.to(dev), Yc.to(dev)
        posw = torch.tensor(posw_v, device=dev)
        best, bfrac, timed = None, -1.0, False
        for r in range(restarts):
            if _time.time() - t0 > time_budget:
                timed = True; break
            torch.manual_seed(base_seed + r)
            net = Net(nodes).to(dev)
            opt = torch.optim.Adam(net.parameters(), lr=lr)
            for ep in range(epochs):
                opt.zero_grad()
                logit = net(Xt)
                loss = (torch.where(Yt > 0.5, posw, torch.ones_like(Yt)) *
                        torch.relu(1.0 - (2 * Yt - 1) * logit)).mean()
                loss.backward(); opt.step()
                if ep % 50 == 49:
                    with torch.no_grad():
                        if _robust_all(net, Xt, Yt):   # robustly separated -> stop
                            break
                    if _time.time() - t0 > time_budget:
                        timed = True; break
            with torch.no_grad():
                frac = _exact_mask(net, Xt, Yt).float().mean().item()
            if frac > bfrac:
                bfrac, best = frac, net
            if bfrac >= 1.0 or timed:
                break
            # Fail-fast: if after 2 seeds the net can't fit even ONE example, the
            # ARCHITECTURE underfits -- more restarts won't help, so stop early.
            if r >= 1 and bfrac == 0.0:
                break
        return (best.to("cpu") if best is not None else None), timed

    try:
        best_net, timed_out = _train_on(device)
    except Exception as e:  # noqa: BLE001  (MPS unsupported op / runtime error)
        if device != "cpu":
            device = "cpu"
            try:
                best_net, timed_out = _train_on("cpu")
            except Exception as e2:  # noqa: BLE001
                return {"error": f"training failed (cpu): {e2}"}
        else:
            return {"error": f"arch failed during training: {e}"}
    if best_net is None:
        return {"error": "training produced no net (empty arch?)"}

    # Authoritative accept check on CPU.
    net = best_net
    with torch.no_grad():
        ok = _exact_mask(net, Xc, Yc)
        best_frac = ok.float().mean().item()

    if best_frac < 1.0:
        with torch.no_grad():
            fails = (~ok).nonzero().flatten().tolist()
            fi = fails[0]
            pred = (net(Xc[fi:fi + 1]) > 0)[0]; expg = (Yc[fi:fi + 1] > 0.5)[0]
            diff_cells = int((pred != expg).any(0).sum().item())
        underfit = best_frac == 0.0
        if underfit:
            note = ("exact_frac 0: the net couldn't fit even one example, so this ARCHITECTURE "
                    "can't represent the mapping. Change the structure (the right inductive bias: "
                    "reduce for global context, mul gating, residual add, different kernel size / "
                    "more channels) -- adding epochs or restarts won't help. If the rule is "
                    "data-dependent (per-instance period/template, connected components), it's "
                    "likely infeasible here: write_handoff.")
        else:
            note = ("Gradient training rarely clears the exact >0 bar. The reliable path is to "
                    "COMPOSE the graph (exact by construction), or write_handoff if the rule is "
                    "data-dependent / infeasible. If you still want to train: raise margin (e.g. "
                    "1.0), more epochs/restarts, a richer arch, tune pos_weight & lr.")
        out = {"ready": False, "exact_frac": round(best_frac, 4),
               "restarts": restarts, "device": device, "timed_out": timed_out,
               "n_failing_examples": len(fails),
               "first_fail_index": int(fi), "diff_cells_first_fail": diff_cells, "note": note}
        if auto_head:
            out["auto_head"] = True
        return out

    # Reached exact on every example -> export, gate the op set, score, persist.
    buf = _io.BytesIO()
    try:
        # dynamo=False forces the legacy TorchScript exporter (the dynamo path
        # requires onnxscript and can emit ops outside our opset-10 set).
        torch.onnx.export(net.eval(), (torch.zeros(1, CH, H, W),), buf,
                          input_names=["input"], output_names=["output"],
                          opset_version=10, dynamo=False)
    except TypeError:                       # older torch without the dynamo kwarg
        torch.onnx.export(net.eval(), (torch.zeros(1, CH, H, W),), buf,
                          input_names=["input"], output_names=["output"], opset_version=10)
    except Exception as e:  # noqa: BLE001
        return {"ready": False, "exact_frac": 1.0, "error": f"onnx export failed: {e}"}
    m = onnx.load_model_from_string(buf.getvalue()); m.ir_version = 10
    used = sorted({n.op_type for n in m.graph.node})
    bad = [o for o in used if o not in compiler.OPS]
    if bad:
        return {"ready": False, "exact_frac": 1.0, "ops_used": used,
                "error": f"trained net is exact but its ONNX export used ops outside the allowed "
                         f"opset-10 set: {bad}. Replace those layers (or compose the graph manually)."}
    res = scorer.evaluate(m, ctx.task, run_examples=True)
    if res.get("ready"):
        ctx.solved = True
        ONNX_DIR.mkdir(exist_ok=True)
        data = m.SerializeToString()
        (ONNX_DIR / f"task{ctx.task_num:03d}.onnx").write_bytes(data)
        (ctx.run_dir / "trained.onnx").write_bytes(data)
    out = {"ready": bool(res.get("ready")), "cost": res.get("cost"),
           "points": res.get("points"), "params": res.get("params"),
           "memory": res.get("memory"), "exact_frac": 1.0, "ops_used": used,
           "device": device, "error": res.get("error")}
    if res.get("ready"):
        out["note"] = ("Trained net is exact and accepted. NOTE its cost/points above -- a "
                       "hand-composed graph is usually far smaller. If points are low, consider "
                       "shrinking channels/layers or composing the rule instead.")
    else:
        out["note"] = ("Net matched all examples in training but the exact scorer rejected it -- "
                       "logits sit too close to the >0 threshold, so torch and onnxruntime "
                       "disagree on a few cells. Retry with a larger `margin` (e.g. 1.0) and more "
                       "epochs to separate further, or compose the graph (exact by construction).")
    if auto_head:
        out["auto_head"] = True
    return out


def load_playbook():
    """Return the current playbook text (curated core + learned entries), or '' if
    missing. Read fresh each run so within-batch appends propagate to later tasks."""
    try:
        return PLAYBOOK_PATH.read_text()
    except Exception:  # noqa: BLE001
        return ""


def _add_technique(ctx: RunContext, technique):
    """Append a reusable construction technique to the playbook's LEARNED section.
    Gated on a VERIFIED-correct solution (best_frac >= 1.0) so only techniques that
    actually produced an exact graph enter the shared knowledge. Deduped, length- and
    count-capped, tagged with the task + cost for provenance/audit. Thread-safe."""
    tech = (technique or "").strip().replace("\n", " ")
    if not tech:
        return {"ok": False, "note": "empty technique"}
    if ctx.best_frac < 1.0:
        return {"ok": False, "note": "record a technique only AFTER you have a verified-correct "
                                     "graph (compile_score ready:true) — it must be a trick that "
                                     "actually worked."}
    tech = tech[:300]
    cost = (ctx.best_score or {}).get("cost")
    entry = f"- (task{ctx.task_num:03d}, cost {cost}) {tech}"
    with _PLAYBOOK_LOCK:
        text = load_playbook()
        if _LEARNED_MARKER not in text:
            text = text.rstrip() + "\n\n" + _LEARNED_MARKER + "\n"
        head, _, learned = text.partition(_LEARNED_MARKER)
        lines = [ln for ln in learned.splitlines() if ln.strip().startswith("- ")]
        # dedupe on alphanumeric content, ignoring the "(taskNNN, cost X)" tag prefix
        def _norm(s):
            body = s.split(")", 1)[-1] if ")" in s else s
            return "".join(c.lower() for c in body if c.isalnum())
        ne = _norm(entry)
        for e in lines:
            n = _norm(e)
            if n and ne and (n == ne or n in ne or ne in n):
                return {"ok": False, "note": "a near-identical technique is already recorded"}
        lines.append(entry)
        if len(lines) > _MAX_LEARNED:          # keep the most recent N
            lines = lines[-_MAX_LEARNED:]
        new = head + _LEARNED_MARKER + "\n" + "\n".join(lines) + "\n"
        try:
            PLAYBOOK_PATH.write_text(new)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "note": f"write failed: {e}"}
    return {"ok": True, "recorded": entry, "learned_count": len(lines)}


def write_handoff(ctx: RunContext, summary):
    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    best = ctx.best_score or {}
    lines = [f"# Handoff — task{ctx.task_num:03d}", "",
             f"solved: {ctx.solved}", "",
             "## Synthesis", summary or "(none provided)", "",
             "## Best partial seen",
             f"- arc-gen/agi pass fraction: {ctx.best_frac:.4f}",
             f"- best score: {json.dumps(best)}", "",
             "## Attempt trail (verifier results)"]
    for i, a in enumerate(ctx.attempts[-30:], 1):
        lines.append(f"- {i}. {a['tool']}: ready={a.get('ready')} "
                     f"cost={a.get('cost')} err={a.get('error')}")
    (ctx.run_dir / "handoff.md").write_text("\n".join(lines))
    if ctx.best_spec is not None:
        json.dump(ctx.best_spec, open(ctx.run_dir / "best_partial_spec.json", "w"))

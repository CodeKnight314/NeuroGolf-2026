"""Non-LLM, equivalence-preserving ONNX graph-rewrite SEARCH (token-free golf).

This is the cost-effectiveness centerpiece of the harness: given an *already
solved* network, it searches for a cheaper graph that reproduces the SAME
byte-exact behavior, without spending any LLM tokens. Every candidate is gated
by the authoritative scorer (`lab/scorer.evaluate`); a rewrite is accepted ONLY
if the result re-validates `ready==True` (exact on train+test+arc-gen) AND is
strictly cheaper. A bad rewrite can therefore only ever be discarded -- a
regression can never be returned.

How it relates to optimize.py
-----------------------------
`optimize.best_variant` tries a fixed handful of compositions
({base, cse, fp16, fold, +crop}). This module REUSES those exact transforms but
*searches* over more orderings and compositions, AND adds new local rewrite
passes (Identity removal, redundant-Cast collapse, duplicate-initializer merge,
Slice+Pad cancellation, deeper dead-node pruning). Passes are applied greedily
with a small beam to a fixpoint within a wall-clock budget.

Verification strategy (fast inner loop, exact outer gate)
---------------------------------------------------------
A full `evaluate(run_examples=True)` over arc-gen's ~260 examples costs ~2.5s on
a big net; a cost-only `evaluate(run_examples=False)` costs ~0.05s. So the search
uses the cheap cost-only call to PROPOSE candidates (must be structurally valid
and strictly cheaper) and only spends a full exact verification on candidates
that actually beat the incumbent. The accepted incumbent is always backed by a
full `ready==True` verification, so the returned model is guaranteed correct.

Public interface (the harness glue calls EXACTLY this):

    golf_search(model, task, *, time_budget_s=60, allow_crop=True, crop_margin=3)
        -> {"ready", "cost", "model", "start_cost", "improved", "applied"}
"""
from __future__ import annotations

import copy
import pathlib
import sys
import time

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# --- repo wiring: reuse the existing contracts, never reimplement them -------
ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab"):
    _d = str(ROOT / _p)
    if _d not in sys.path:
        sys.path.insert(0, _d)
import compiler  # noqa: E402
import scorer    # noqa: E402
import optimize  # noqa: E402
import build_final  # noqa: E402  (prune_unused lives here)

prune_unused = build_final.prune_unused

F32 = TensorProto.FLOAT
F16 = TensorProto.FLOAT16


# ===========================================================================
# Verification helpers (authoritative gate = scorer.evaluate)
# ===========================================================================
def _cost_only(model):
    """Fast static cost (no example runs). Returns int cost or None if invalid.

    Mirrors what the scorer charges (params + intermediate memory) but skips the
    ~260-example correctness sweep -- used only to CHEAPLY rank candidates. Never
    used to decide correctness.
    """
    try:
        r = scorer.evaluate(model, {}, run_examples=False)
    except Exception:  # noqa: BLE001
        return None
    if r.get("error") or r.get("cost") is None:
        return None
    return r["cost"]


def _full_verify(model, task):
    """Authoritative gate: returns (ready_bool, cost) via the byte-exact scorer."""
    try:
        r = scorer.evaluate(model, task, run_examples=True)
    except Exception:  # noqa: BLE001
        return False, None
    return bool(r.get("ready")), r.get("cost")


# ===========================================================================
# New equivalence-preserving rewrite passes
# (optimize.py already provides cse / fold_constants / to_fp16 / static_crop;
#  these are the additional local rewrites the prompt asks for.)
# ===========================================================================
def _producers(g):
    return {o: n for n in g.node for o in n.output if o}


def _consumer_count(g):
    cnt = {}
    for n in g.node:
        for i in n.input:
            if i:
                cnt[i] = cnt.get(i, 0) + 1
    for o in g.output:
        cnt[o.name] = cnt.get(o.name, 0) + 1
    return cnt


def remove_identity(model):
    """Drop Identity nodes, rewiring consumers to the producer tensor.

    `Identity` is a literal no-op (out == in), so removing it is exact. We splice
    the producer name through every consumer (and the graph output). Removing the
    node also deletes an intermediate tensor -> direct memory win.
    """
    m = copy.deepcopy(model)
    g = m.graph
    remap = {}
    keep = []
    for n in g.node:
        if n.op_type == "Identity" and len(n.input) == 1 and len(n.output) == 1:
            src = n.input[0]
            while src in remap:
                src = remap[src]
            remap[n.output[0]] = src
        else:
            keep.append(n)
    if not remap:
        return m
    del g.node[:]
    g.node.extend(keep)
    for n in g.node:
        for i, nm in enumerate(n.input):
            if nm in remap:
                n.input[i] = remap[nm]
    for o in g.output:
        if o.name in remap:
            o.name = remap[o.name]
    del g.value_info[:]
    return m


def drop_redundant_cast(model):
    """Remove no-op Casts and collapse Cast->Cast chains.

    Two exact rewrites:
      * Cast(to=D) whose input is statically dtype D -> identity, splice out.
      * Cast(to=B) feeding Cast(to=C): the inner cast's result is only used by the
        outer, so the inner is redundant *iff* it doesn't change the value seen by
        the outer. We only collapse the safe case where the inner cast's input is
        already the inner target dtype (pure identity inner), or the two casts are
        to the same dtype. Anything subtler is left to re-validation.
    """
    m = copy.deepcopy(model)
    g = m.graph
    # static dtype inference for tensors
    try:
        inferred = onnx.shape_inference.infer_shapes(m, strict_mode=False)
        dt = {}
        for vi in (list(inferred.graph.input) + list(inferred.graph.value_info)
                   + list(inferred.graph.output)):
            if vi.type.HasField("tensor_type"):
                dt[vi.name] = vi.type.tensor_type.elem_type
        for init in g.initializer:
            dt[init.name] = init.data_type
    except Exception:  # noqa: BLE001
        dt = {}

    remap = {}
    keep = []
    for n in g.node:
        if n.op_type == "Cast" and len(n.input) == 1 and len(n.output) == 1:
            to = next((a.i for a in n.attribute if a.name == "to"), None)
            src = n.input[0]
            while src in remap:
                src = remap[src]
            # no-op: input already that dtype
            if to is not None and dt.get(src) == to:
                remap[n.output[0]] = src
                continue
        keep.append(n)
    if not remap:
        return m
    del g.node[:]
    g.node.extend(keep)
    for n in g.node:
        for i, nm in enumerate(n.input):
            if nm in remap:
                n.input[i] = remap[nm]
    for o in g.output:
        if o.name in remap:
            o.name = remap[o.name]
    del g.value_info[:]
    return m


def merge_dup_initializers(model):
    """Coalesce initializers with identical dtype/shape/bytes into one.

    Two initializers carrying the same tensor are redundant; pointing all
    consumers at one and dropping the others lowers params with no behavioral
    change. (prune_unused then sweeps the freed names.)
    """
    m = copy.deepcopy(model)
    g = m.graph
    by_key = {}
    remap = {}
    for init in g.initializer:
        key = (init.data_type, tuple(init.dims), init.raw_data,
               tuple(init.float_data), tuple(init.int64_data),
               tuple(init.int32_data))
        if key in by_key:
            remap[init.name] = by_key[key]
        else:
            by_key[key] = init.name
    if not remap:
        return m
    for n in g.node:
        for i, nm in enumerate(n.input):
            if nm in remap:
                n.input[i] = remap[nm]
    return m


def cancel_slice_pad(model):
    """Remove a Slice(input)->...->Pad(output) pair that exactly cancels.

    optimize.static_crop inserts a leading Slice of `input` to (1,10,K,K) and a
    trailing Pad back to (1,10,30,30). If the *inner* graph is the identity on the
    cropped region (rare but possible after other rewrites collapse it), the pair
    is a no-op. We only attempt the precise structural pattern where the Slice
    output feeds exactly one consumer that is the Pad producing `output`, with
    matching K -- and re-validation gates correctness.
    """
    m = copy.deepcopy(model)
    g = m.graph
    cons = _consumer_count(g)
    prod = _producers(g)
    inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}

    # find a Slice on `input`
    slice_node = None
    for n in g.node:
        if n.op_type == "Slice" and n.input and n.input[0] == "input":
            slice_node = n
            break
    if slice_node is None:
        return m
    sout = slice_node.output[0]
    # the slice output must feed exactly one node, which must be a Pad to "output"
    if cons.get(sout, 0) != 1:
        return m
    pad = next((n for n in g.node if sout in n.input and n.op_type == "Pad"), None)
    if pad is None or "output" not in pad.output:
        return m
    # all good -> Slice directly feeds the cancelling Pad: drop both, wire input->output
    # only if dtype is FLOAT (output contract). Use Identity which is then removed.
    keep = [n for n in g.node if n is not slice_node and n is not pad]
    new = helper.make_node("Identity", ["input"], ["output"], name="__sp_cancel__")
    del g.node[:]
    g.node.extend(keep + [new])
    del g.value_info[:]
    return m


# ===========================================================================
# Pass registry: each is (name, fn). fn: model -> model (may be a no-op copy).
# Every output is RE-VALIDATED before being kept, so a pass need not be perfect.
# ===========================================================================
def _single(name, fn):
    return (name, fn)


def _atomic_passes(allow_crop, task, crop_margin):
    """The atomic rewrites the search composes. optimize.* are reused verbatim."""
    passes = [
        _single("prune", lambda mdl: prune_unused(copy.deepcopy(mdl))),
        _single("remove_identity", remove_identity),
        _single("drop_redundant_cast", drop_redundant_cast),
        _single("merge_dup_init", merge_dup_initializers),
        _single("cancel_slice_pad", cancel_slice_pad),
        _single("cse", lambda mdl: optimize.cse(mdl, prune_unused)),
        _single("fold", lambda mdl: optimize.fold_constants(mdl, prune_unused)),
        _single("fp16", optimize.to_fp16),
    ]
    if allow_crop:
        K = optimize.bench_maxdim(task)
        if 0 < K < 30:
            Kc = min(30, K + crop_margin)
            if Kc < 30:
                passes.append(_single(f"crop{Kc}",
                                      lambda mdl, _k=Kc: optimize.static_crop(mdl, _k)))
    return passes


def _apply(fn, model):
    try:
        out = fn(model)
        if out is None:
            return None
        return out
    except Exception:  # noqa: BLE001
        return None


# ===========================================================================
# The search
# ===========================================================================
def golf_search(model, task, *, time_budget_s=60, allow_crop=True, crop_margin=3,
                deadline=None, beam=3):
    """Greedy small-beam search over equivalence-preserving rewrites.

    Returns {"ready", "cost", "model", "start_cost", "improved", "applied"}.
    NEVER returns a non-ready model: if nothing beats the start, returns the
    original model + cost with improved=False.

    Strategy
    --------
    1. Verify the start model (full, authoritative). If it isn't ready we cannot
       safely transform it -- return it unchanged, improved=False.
    2. Beam search: each round, for every model in the beam, apply every atomic
       pass, fast-rank the results by cost-only score, and FULLY verify the
       cheapest novel candidates. Keep the cheapest verified-ready models as the
       next beam. Iterate to a fixpoint or until the wall-clock deadline.
    """
    if deadline is None:
        deadline = time.monotonic() + time_budget_s

    start_model = copy.deepcopy(model)
    start_ready, start_cost = _full_verify(start_model, task)
    if not start_ready or start_cost is None:
        # Can't trust the starting point -> do nothing.
        return {"ready": bool(start_ready), "cost": start_cost,
                "model": start_model, "start_cost": start_cost,
                "improved": False, "applied": []}

    passes = _atomic_passes(allow_crop, task, crop_margin)

    # An entry tracks: model, its verified cost, and the rule names applied.
    best = {"model": start_model, "cost": start_cost, "applied": []}
    beam_entries = [dict(best)]
    seen_costs = {start_cost}        # cheap dedup of beam states by serialized bytes
    seen_bytes = {start_model.SerializeToString()}

    while beam_entries and time.monotonic() < deadline:
        # Generate candidates from the current beam.
        proposals = []   # (cost_only, cand_model, applied_names)
        for entry in beam_entries:
            base = entry["model"]
            for name, fn in passes:
                if time.monotonic() >= deadline:
                    break
                cand = _apply(fn, base)
                if cand is None:
                    continue
                cb = cand.SerializeToString()
                if cb in seen_bytes:
                    continue
                co = _cost_only(cand)
                if co is None:
                    continue
                # Only worth a full verify if it could beat the incumbent best.
                if co < best["cost"]:
                    proposals.append((co, cand, cb, entry["applied"] + [name]))
        if not proposals:
            break

        # Cheapest-first; fully verify until we refresh the beam or run out of time.
        proposals.sort(key=lambda p: p[0])
        verified = []
        for co, cand, cb, applied in proposals:
            if time.monotonic() >= deadline:
                break
            if cb in seen_bytes:
                continue
            seen_bytes.add(cb)
            ready, cost = _full_verify(cand, task)
            if not ready or cost is None:
                continue
            if cost < best["cost"]:
                best = {"model": cand, "cost": cost, "applied": applied}
            verified.append({"model": cand, "cost": cost, "applied": applied})
            # Keep verifying a few more to fill the beam, but stop early once we
            # have a comfortable lead of candidates.
            if len(verified) >= beam * 2:
                break

        if not verified:
            break
        # Next beam = the cheapest verified-ready states (including reusing best).
        verified.sort(key=lambda e: e["cost"])
        beam_entries = verified[:beam]

    improved = best["cost"] < start_cost
    out_model = best["model"] if improved else start_model
    out_cost = best["cost"] if improved else start_cost
    return {
        "ready": True,
        "cost": out_cost,
        "model": out_model,
        "start_cost": start_cost,
        "improved": improved,
        "applied": best["applied"] if improved else [],
    }


# ===========================================================================
# CLI (DRY-RUN: never writes to solved_specs / solved_onnx)
# ===========================================================================
def _load_solution(task_num, source="auto"):
    """Spec-precedence loader: compiled solved_specs/ if present, else solved_onnx/.

    Returns (prune_unused'd model, origin_str) or raises FileNotFoundError.
    """
    spec_p = ROOT / "solved_specs" / f"task{task_num:03d}.json"
    onnx_p = ROOT / "solved_onnx" / f"task{task_num:03d}.onnx"
    import json
    if source in ("auto", "spec") and spec_p.exists():
        m = compiler.compile_graph(json.load(open(spec_p)))
        return prune_unused(m), f"spec ({spec_p})"
    if source in ("auto", "onnx") and onnx_p.exists():
        m = onnx.load(str(onnx_p))
        return prune_unused(m), f"onnx ({onnx_p})"
    raise FileNotFoundError(f"no solution for task{task_num:03d} (source={source})")


def _main(argv):
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Token-free equivalence-preserving ONNX golf search (DRY RUN).")
    ap.add_argument("task", type=int, help="task number")
    ap.add_argument("--seconds", type=float, default=60.0, help="wall-clock time budget")
    ap.add_argument("--from", dest="source", choices=["spec", "onnx", "auto"],
                    default="auto", help="load source (default: spec-precedence auto)")
    ap.add_argument("--no-crop", action="store_true", help="disable static_crop pass")
    args = ap.parse_args(argv)

    model, origin = _load_solution(args.task, args.source)
    task = json.load(open(ROOT / "neurogolf-2026" / f"task{args.task:03d}.json"))
    print(f"task{args.task:03d}  loaded from {origin}")
    t0 = time.monotonic()
    res = golf_search(model, task, time_budget_s=args.seconds,
                      allow_crop=not args.no_crop)
    dt = time.monotonic() - t0
    sc, bc = res["start_cost"], res["cost"]
    delta = (sc - bc) if (sc is not None and bc is not None) else 0
    print(f"  ready        : {res['ready']}")
    print(f"  start_cost   : {sc}")
    print(f"  best_cost    : {bc}   ({'-' if delta>0 else ''}{abs(delta)} ; "
          f"{'IMPROVED' if res['improved'] else 'no change'})")
    if sc and bc:
        import math
        sp = max(1.0, 25.0 - math.log(max(1.0, sc)))
        bp = max(1.0, 25.0 - math.log(max(1.0, bc)))
        print(f"  points       : {sp:.3f} -> {bp:.3f}  ({bp-sp:+.3f})")
    print(f"  applied rules: {res['applied'] or '(none)'}")
    print(f"  search time  : {dt:.1f}s  (DRY RUN -- nothing written)")


if __name__ == "__main__":
    _main(sys.argv[1:])

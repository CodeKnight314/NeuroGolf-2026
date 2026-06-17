"""Cost-reducing, correctness-preserving post-processing for assembled models.

Applied at submission-assembly time (see build_final.py) AFTER prune_unused and
ALWAYS gated behind the byte-exact scorer: each candidate variant is only kept if
it re-validates `ready` (exact on train+test+arc-gen) AND is cheaper. The source
`solved_specs/` are never touched. Because selection re-verifies every variant, a
buggy transform or an fp16 rounding error can only ever fall back to the original
model -- a regression cannot ship.

Why this works (the two cost terms): cost = params + sum over
intermediate tensors of (num_elements x dtype_itemsize). The solved nets are
dominated by full-grid float32 intermediates -- (1,10,30,30)=36000 bytes,
(1,9,30,30)=32400 -- carrying 0/1 masks and small integers. Those values are
exactly representable in float16, so retyping the interior to fp16 halves every
such tensor (-ln(2) ~ +0.69 pts on a memory-dominated net) while staying exact.

Transforms
----------
  cse(model, prune)  : merge nodes with identical (op_type, inputs, attrs);
                       algebraically exact. `prune` drops the freed nodes.
  to_fp16(model)     : retype float32 intermediates -> float16; input/output stay
                       float32 via two boundary Casts. (The boundary casts cost
                       ~36 KB fixed, so this only wins on nets with >= ~3 full-grid
                       intermediates -- the selector discards it otherwise.)
  static_crop(model, K): Slice input to (1,10,K,K), run the graph at KxK, Pad back
                       to 30x30 as the final node. Shrinks every shape-polymorphic
                       intermediate by (K/30)^2 (e.g. K=10 -> 9x cheaper). NOTE: this
                       is correct only for grids <= K. K is taken from the observed
                       benchmark max + a safety margin; arc-gen's 260+ examples gate
                       it, but unlike fp16/cse it is NOT provably size-robust on the
                       hidden set -- so it is OPT-IN (allow_crop=True) and defaults off.
  best_variant(...)  : try {base, cse, fp16(cse), fp16(base)} (+ crop variants when
                       allowed) and return the cheapest that re-validates ready,
                       tagged in result["opt"].
"""
from __future__ import annotations

import copy

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F32 = TensorProto.FLOAT
F16 = TensorProto.FLOAT16


# ---------------------------------------------------------------------------
# Common-subexpression elimination (algebraically exact)
# ---------------------------------------------------------------------------
def _sig(node):
    attrs = sorted((a.name, a.SerializeToString()) for a in node.attribute)
    return (node.op_type, tuple(node.input), tuple(attrs))


def cse(model, prune=None):
    """Merge nodes that compute the identical op on identical inputs/attrs.

    Constant nodes are left alone (cheap, and merging risks output-name churn).
    Iterates to a fixpoint so chains collapse. If `prune` is given it is called
    at the end to drop the now-unreferenced merged nodes/initializers.
    """
    m = copy.deepcopy(model)
    g = m.graph
    changed = True
    while changed:
        changed = False
        seen, remap = {}, {}
        for node in g.node:
            for i, nm in enumerate(node.input):
                if nm in remap:
                    node.input[i] = remap[nm]
        for node in list(g.node):
            if node.op_type == "Constant":
                continue
            sig = _sig(node)
            keep = seen.get(sig)
            if keep is not None and len(keep) == len(node.output):
                for old_o, keep_o in zip(node.output, keep):
                    if old_o and keep_o:
                        remap[old_o] = keep_o
                g.node.remove(node)
                changed = True
            else:
                seen[sig] = list(node.output)
        for node in g.node:
            for i, nm in enumerate(node.input):
                if nm in remap:
                    node.input[i] = remap[nm]
        for o in g.output:
            if o.name in remap:
                o.name = remap[o.name]
    return prune(m) if prune else m


# ---------------------------------------------------------------------------
# Constant subgraph folding (input-independent tensors: memory -> params)
# ---------------------------------------------------------------------------
def _const_closure(g):
    """Names of all tensors whose value does NOT depend on `input`.

    Seed with initializers + Constant-node outputs, then propagate through any
    node all of whose (non-empty) inputs are already const, to a fixpoint.
    """
    const = {i.name for i in g.initializer}
    const |= {i.values.name for i in g.sparse_initializer}
    for n in g.node:
        if n.op_type == "Constant":
            const |= {o for o in n.output if o}
    changed = True
    while changed:
        changed = False
        for n in g.node:
            if n.op_type == "Constant":
                continue
            outs = [o for o in n.output if o]
            ins = [i for i in n.input if i]
            if outs and ins and all(o in const for o in outs):
                continue
            if outs and ins and all(i in const for i in ins):
                for o in outs:
                    const.add(o)
                changed = True
    return const


def fold_constants(model, prune=None):
    """Replace input-independent computed tensors with initializers.

    A coordinate/mask tensor built from constants (e.g. ROW/COL ranges, fixed
    Less/Greater/triangular masks) is the SAME for every input, yet costs full
    intermediate memory (a (1,10,30,30) f32 = 36000 bytes). Materializing it as
    an initializer moves it to params (element COUNT -- 4x cheaper for f32) and
    lets the producing nodes be pruned. Boundary const tensors (those consumed by
    a genuinely input-dependent node) are evaluated once via onnxruntime on a zero
    input -- exact, since they are input-independent. Re-validation gates the rest.
    """
    import onnxruntime as ort
    m = copy.deepcopy(model)
    g = m.graph
    const = _const_closure(g)
    init_names = {i.name for i in g.initializer}
    init_names |= {i.values.name for i in g.sparse_initializer}
    io = {t.name for t in list(g.input) + list(g.output)}
    produced = {o: n for n in g.node for o in n.output if o}

    # boundary = const tensor produced by a node (not an initializer), consumed by
    # a node that is NOT fully const (i.e. mixes in input-dependent data). Exclude
    # graph io (an all-const output is degenerate and can't become an initializer).
    boundary = set()
    for n in g.node:
        ins = [i for i in n.input if i]
        n_fully_const = bool(ins) and all(i in const for i in ins) and n.op_type != "Constant"
        if n_fully_const:
            continue
        for i in ins:
            if i in const and i in produced and i not in init_names and i not in io:
                boundary.add(i)
    boundary = sorted(boundary)
    if not boundary:
        return prune(m) if prune else m

    # evaluate boundary tensors (ORT, optimizations OFF so intermediates survive)
    probe = copy.deepcopy(model)
    inferred = onnx.shape_inference.infer_shapes(probe)
    types = {vi.name: vi.type for vi in
             list(inferred.graph.value_info) + list(inferred.graph.output)
             + list(inferred.graph.input)}
    pg = probe.graph
    del pg.output[:]
    for t in boundary:
        vi = pg.output.add()
        vi.name = t
        if t in types:
            vi.type.CopyFrom(types[t])
    so = ort.SessionOptions()
    so.log_severity_level = 4   # silence cosmetic Removing-initializer logging
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(probe.SerializeToString(), so,
                                providers=["CPUExecutionProvider"])
    zero = np.zeros((1, 10, 30, 30), dtype=np.float32)
    vals = dict(zip(boundary, sess.run(boundary, {"input": zero})))

    # drop every fully-const node; add initializers for the boundary tensors
    keep = []
    for n in g.node:
        outs = [o for o in n.output if o]
        if outs and all(o in const for o in outs):
            continue  # entire const subgraph (incl. boundary producers) removed
        keep.append(n)
    del g.node[:]
    g.node.extend(keep)
    for t, v in vals.items():
        g.initializer.append(numpy_helper.from_array(np.asarray(v), t))

    # drop initializers no longer referenced (they would still cost params)
    used = {i for n in g.node for i in n.input if i} | io
    kept_inits = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(kept_inits)
    del g.value_info[:]
    return prune(m) if prune else m


# ---------------------------------------------------------------------------
# Exact params compression (initializer-only; survives the grader's sanitizer)
# ---------------------------------------------------------------------------
def dedup_initializers(model, prune=None):
    """Merge byte-identical initializers to one canonical name; rewire consumers + prune.

    Two initializers with the same (dtype, shape, raw bytes) are the SAME tensor, so every
    consumer is unaffected -- algebraically exact. The scorer counts each copy's elements
    separately, so collapsing N copies of a K-element constant saves (N-1)*K params for free.
    (golf_search has an equivalent pass; this wires it into build_final's --optimize path.)
    """
    m = copy.deepcopy(model)
    g = m.graph
    canon, remap = {}, {}
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        key = (int(init.data_type), tuple(arr.shape), arr.tobytes())
        if key in canon:
            remap[init.name] = canon[key]
        else:
            canon[key] = init.name
    if remap:
        for n in g.node:
            for i, nm in enumerate(n.input):
                if nm in remap:
                    n.input[i] = remap[nm]
        for o in g.output:
            if o.name in remap:
                o.name = remap[o.name]
    return prune(m) if prune else m


# Elementwise ops that broadcast a scalar operand identically to a uniform tensor.
# Shape/structure-defining inputs (Conv/Gemm/MatMul weights, Pad pads, Reshape shape,
# Gather indices, Slice starts/ends, Tile repeats, Expand shape, ...) are NOT here, so a
# uniform weight feeding those is never scalarized. The rare case where the uniform tensor
# was the shape-DEFINING broadcast operand (so scalarizing changes the output shape) is
# caught by best_variant's byte-exact re-validation -> the variant is discarded.
_BCAST_SAFE = {"Add", "Sub", "Mul", "Div", "Greater", "Less", "Equal", "Max", "Min",
               "Where", "Pow", "And", "Or", "Xor", "Mod", "Sum", "Mean", "GreaterOrEqual",
               "LessOrEqual"}


def scalarize_uniform(model, prune=None):
    """Replace an initializer whose elements are ALL identical with a 1-element scalar,
    when every consumer is an elementwise broadcast op (ONNX broadcasts the scalar to the
    same result). A [1,1,30,1] all-zero tensor (30 params) -> a 1-param scalar."""
    m = copy.deepcopy(model)
    g = m.graph
    consumers = {}
    for n in g.node:
        for nm in n.input:
            if nm:
                consumers.setdefault(nm, []).append(n.op_type)
    changed = False
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if arr.size <= 1:
            continue
        if not bool(np.all(arr == arr.flat[0])):
            continue
        ops = consumers.get(init.name, [])
        if not ops or any(op not in _BCAST_SAFE for op in ops):
            continue
        init.CopyFrom(numpy_helper.from_array(
            np.array([arr.flat[0]], dtype=arr.dtype), init.name))
        changed = True
    if changed and prune:
        return prune(m)
    return m


def compress_params(model, prune=None):
    """Dedup byte-identical initializers, then scalarize uniform ones. Both exact."""
    return scalarize_uniform(dedup_initializers(model, prune), prune)


# ---------------------------------------------------------------------------
# float32 -> float16 interior retype (input/output stay float32)
# ---------------------------------------------------------------------------
def to_fp16(model):
    """Retype every float32 intermediate to float16; keep input/output float32.

    Initializers and Constant/Cast-to-float values are downcast in place (params
    count is element-count, so it is unchanged); the graph input is fed through a
    Cast->fp16 and the graph output through a Cast->fp32. Dtype then propagates
    through the dtype-preserving ops, so all interior float tensors become fp16.
    """
    m = copy.deepcopy(model)
    g = m.graph
    # A constant > fp16 max (65504) saturates to inf; that just makes the variant
    # fail re-validation and fall back to base, so suppress the noisy overflow warn.
    with np.errstate(over="ignore"):
        for init in g.initializer:
            if init.data_type == F32:
                arr = numpy_helper.to_array(init).astype(np.float16)
                init.CopyFrom(numpy_helper.from_array(arr, init.name))
        for node in g.node:
            if node.op_type == "Cast":
                for a in node.attribute:
                    if a.name == "to" and a.i == F32:
                        a.i = F16
            elif node.op_type == "Constant":
                for a in node.attribute:
                    if a.name == "value" and a.t.data_type == F32:
                        a.t.CopyFrom(numpy_helper.from_array(
                            numpy_helper.to_array(a.t).astype(np.float16)))
    for node in g.node:
        for i, nm in enumerate(node.input):
            if nm == "input":
                node.input[i] = "input_h16"
            elif nm == "output":
                node.input[i] = "output_h16"
        for i, nm in enumerate(node.output):
            if nm == "output":
                node.output[i] = "output_h16"
    g.node.insert(0, helper.make_node("Cast", ["input"], ["input_h16"],
                                      to=F16, name="cast_in_h16"))
    g.node.append(helper.make_node("Cast", ["output_h16"], ["output"],
                                   to=F32, name="cast_out_f32"))
    del g.value_info[:]
    return m


# ---------------------------------------------------------------------------
# Static spatial crop (NOT provably size-robust -- opt-in)
# ---------------------------------------------------------------------------
def bench_maxdim(task):
    """Largest row/col count over every input AND output grid in the benchmark."""
    mx = 0
    for ex in task.get("train", []) + task.get("test", []) + task.get("arc-gen", []):
        for g in (ex["input"], ex["output"]):
            if g:
                mx = max(mx, len(g), len(g[0]))
    return mx


def static_crop(model, K):
    """Slice `input` to (1,10,K,K), let the graph run at KxK, Pad back to 30x30.

    Exact iff the transform is size-local and every grid (in and out) fits in KxK:
    the cropped-off cells are all-zero padding, and global Reduce* over them
    contribute 0. Graphs with size-30/900 constants or Reshapes break the shape
    chain -> the variant fails re-validation and is discarded by best_variant.
    opset-10: Slice takes starts/ends/axes as INPUTS; Pad takes pads as ATTRIBUTE.
    """
    m = copy.deepcopy(model)
    g = m.graph
    g.initializer.extend([
        numpy_helper.from_array(np.array([0, 0], dtype=np.int64), "crop_starts"),
        numpy_helper.from_array(np.array([K, K], dtype=np.int64), "crop_ends"),
        numpy_helper.from_array(np.array([2, 3], dtype=np.int64), "crop_axes")])
    for node in g.node:
        for i, nm in enumerate(node.input):
            if nm == "input":
                node.input[i] = "input_crop"
            elif nm == "output":
                node.input[i] = "output_crop"
        for i, nm in enumerate(node.output):
            if nm == "output":
                node.output[i] = "output_crop"
    g.node.insert(0, helper.make_node(
        "Slice", ["input", "crop_starts", "crop_ends", "crop_axes"],
        ["input_crop"], name="crop_in"))
    g.node.append(helper.make_node(
        "Pad", ["output_crop"], ["output"], mode="constant",
        pads=[0, 0, 0, 0, 0, 0, 30 - K, 30 - K], value=0.0, name="crop_out_pad"))
    del g.value_info[:]
    return m


# ---------------------------------------------------------------------------
# Selector: cheapest variant that re-validates ready
# ---------------------------------------------------------------------------
def best_variant(model, task, validate, prune=None, *, min_cost=60000,
                 allow_crop=False, crop_margin=3):
    """Return (best_model, validate_result) for the cheapest READY variant.

    `validate(model, task)` must return a dict with at least 'ready' and 'cost'
    (build_final._validate). `prune` is the dead-node pruner used after CSE. The
    base model is validated first; variants are attempted only if the base is
    ready and its cost clears `min_cost` (below that, fp16's ~36 KB boundary-cast
    overhead almost never pays off -- pure speed gate, never affects correctness).
    result['opt'] records which transform won ('base'|'cse'|'fp16'|'cse+fp16').
    """
    base_r = validate(model, task)
    base_r = dict(base_r)
    base_r["opt"] = "base"
    if not base_r.get("ready") or base_r.get("cost") is None:
        return model, base_r
    best_m, best_r = model, base_r
    cost = base_r["cost"]

    variants = []
    # Always-on EXACT params compression (dedup byte-identical inits + scalarize uniform
    # ones). Cheap, never raises cost, and -- unlike fp16/crop -- has NO cost gate: it is the
    # one win available to params-heavy small nets (specs, single convs). Re-validation gates
    # the rare scalarize shape-broadcast case. comp also becomes a base for cse/fp16 below so
    # the params win STACKS with the memory wins.
    comp = None
    try:
        comp = compress_params(model, prune)
        variants.append(("comp", comp))
    except Exception:  # noqa: BLE001
        comp = None

    # fp16/cse only pay above their ~36 KB boundary-cast break-even.
    if cost >= min_cost:
        bases = [("", model)] + ([("comp+", comp)] if comp is not None else [])
        for pfx, bm in bases:
            try:
                c = cse(bm, prune)
                variants.append((pfx + "cse", c))
                variants.append((pfx + "cse+fp16", to_fp16(c)))
            except Exception:  # noqa: BLE001 - any transform failure just skips that variant
                pass
            try:
                variants.append((pfx + "fp16", to_fp16(bm)))
            except Exception:  # noqa: BLE001
                pass
        # Constant-folding: input-independent tensors move memory -> params (4x
        # cheaper for f32). Compose with cse (dedup folded inits) and fp16 (halve
        # the surviving input-dependent interior). Each is re-validated below.
        try:
            f = fold_constants(model, prune)
            variants.append(("fold", f))
            fc = cse(f, prune)
            variants.append(("fold+cse", fc))
            variants.append(("fold+cse+fp16", to_fp16(fc)))
        except Exception:  # noqa: BLE001
            pass

    # Opt-in static crop: pays at much lower cost than fp16 (it shrinks every
    # intermediate multiplicatively, not by a fixed factor), so it gets its own low
    # gate. NOT provably size-robust -- the hidden set could exceed K; margin buys
    # headroom and re-validation gates the rest. For tiny K, crop-alone often beats
    # crop+fp16 (boundary casts outweigh the saving), so try both.
    if allow_crop and cost >= 5000:
        K = bench_maxdim(task)
        if 0 < K < 30:
            K = min(30, K + crop_margin)
            if K < 30:
                try:
                    cr = static_crop(model, K)
                    variants.append((f"crop{K}", cr))
                    variants.append((f"crop{K}+cse+fp16", to_fp16(cse(cr, prune))))
                except Exception:  # noqa: BLE001
                    pass

    for tag, cand in variants:
        try:
            r = validate(cand, task)
        except Exception:  # noqa: BLE001
            continue
        if r.get("ready") and r.get("cost") is not None and r["cost"] < best_r["cost"]:
            r = dict(r)
            r["opt"] = tag
            best_m, best_r = cand, r
    return best_m, best_r


# ---------------------------------------------------------------------------
# Per-node cost attribution (golf targeting: "which node eats the most")
# ---------------------------------------------------------------------------
_DT_BYTES = {TensorProto.FLOAT: 4, TensorProto.FLOAT16: 2, TensorProto.DOUBLE: 8,
             TensorProto.INT64: 8, TensorProto.INT32: 4, TensorProto.INT8: 1,
             TensorProto.UINT8: 1, TensorProto.BOOL: 1, TensorProto.INT16: 2,
             TensorProto.UINT16: 2}


def cost_breakdown(model, top=10):
    """Attribute the params+memory cost to graph nodes/initializers for golf targeting.

    memory = sum over INTERMEDIATE tensors (a node output that is neither `input`/
    `output` nor an initializer) of num_elements x dtype_itemsize -- so it is
    attributed to the NODE that produces it. params = initializer + Constant-node
    element counts -- attributed to initializers (graph-level) / the Constant node.
    Returns totals plus the `top` heaviest nodes (by output memory) and initializers
    (by element count), so an agent sees exactly where to cut. Static shape inference;
    a tensor whose shape can't be inferred is flagged in `unknown`."""
    import math
    try:
        m = onnx.shape_inference.infer_shapes(model, strict_mode=False, data_prop=True)
    except Exception:  # noqa: BLE001
        m = model
    g = m.graph
    init_names = {i.name for i in g.initializer}
    init_names |= {i.values.name for i in g.sparse_initializer}
    io = {t.name for t in list(g.input) + list(g.output)}
    shapes = {}
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        tt = vi.type.tensor_type
        dims = [d.dim_value for d in tt.shape.dim]
        if dims and all(d > 0 for d in dims):
            shapes[vi.name] = (dims, tt.elem_type)

    node_rows, total_mem, unknown = [], 0, 0
    for node in g.node:
        nmem, elems = 0, 0
        for o in node.output:
            if not o or o in io or o in init_names:
                continue
            if o in shapes:
                dims, et = shapes[o]
                ne = math.prod(dims)
                elems += ne
                nmem += ne * _DT_BYTES.get(et, 4)
            else:
                unknown += 1
        if nmem:
            node_rows.append({"node": node.name or node.op_type, "op": node.op_type,
                              "out_bytes": nmem, "out_elems": elems})
            total_mem += nmem

    init_rows, total_params = [], 0
    for init in g.initializer:
        n = int(math.prod(init.dims)) if init.dims else 1
        total_params += n
        init_rows.append({"init": init.name, "params": n})
    for node in g.node:
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value":
                    n = int(math.prod(a.t.dims)) if a.t.dims else 1
                    total_params += n
                    init_rows.append({"init": f"{node.name or 'Constant'}.value", "params": n})

    node_rows.sort(key=lambda r: -r["out_bytes"])
    init_rows.sort(key=lambda r: -r["params"])
    return {
        "params": total_params, "memory": total_mem,
        "cost": total_params + total_mem,
        "n_nodes": len(g.node), "n_intermediates": len(node_rows),
        "unknown_shape_outputs": unknown,
        "top_nodes": node_rows[:top],
        "top_initializers": init_rows[:top],
    }

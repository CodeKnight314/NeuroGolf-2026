"""exact_compress.py — mechanical exact ONNX compression passes, ported from
galaxy2025's public artifact (tmp/kernel_src/galaxy2025__neurogolf-public-artifact-v1).

Three passes, applied in sequence per net, each individually audited:
  1. axis-broadcast compression: initializers (and Constant-node tensors) that are
     constant along an axis get that axis squeezed to 1; broadcasting restores it.
     Guarded by a consumer whitelist (SAFE_BROADCAST_OPS) + checker/strict shape
     inference + full re-validation (the "larger operand" footgun reverts here).
  2. Constant-node -> initializer conversion (Constant outputs count as MEMORY,
     initializers as params only) + ConstantOfShape -> materialized initializer.
  3. bounded static-subgraph folding: constant-only chains of whitelisted ops with
     results <= 5000 elements collapse into one initializer (fixpoint), then
     unused-initializer prune + dedup.

Validation contract per net and per pass: lab/scorer.evaluate(run_examples=True)
must report ready==True AND strictly lower cost, else THAT pass is reverted for
that net. Final adoption goes through work/gate.py (atomic, re-validates).

Usage:
  python3 work/exact_compress.py <task_num>
  python3 work/exact_compress.py --all

Eligibility (enforced in both modes):
  - skip task 158 (hidden-set fragile to scalar-style compression)
  - skip gate-refused tasks 74,96,115,117,146,286,287,325 (local fp16 op gap)
  - skip tasks where work/best/taskNNN.onnx differs from submission/taskNNN.onnx
    (unverified public-blend nets pending Kaggle verification)
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "lab"):
    d = str(ROOT / _p)
    if d not in sys.path:
        sys.path.insert(0, d)

import numpy as np            # noqa: E402
import onnx                   # noqa: E402
from onnx import numpy_helper  # noqa: E402
import scorer                 # noqa: E402
import build_final            # noqa: E402

WORK = ROOT / "work"
BEST = WORK / "best"
SUBMISSION = ROOT / "submission"
COSTS = WORK / "costs.json"
TMPDIR = WORK / "tmp_exact"
LOGFILE = WORK / "exact_compress_log.jsonl"

GATE_REFUSED = {74, 96, 115, 117, 146, 286, 287, 325}
SKIP_TASKS = {158} | GATE_REFUSED

STATIC_FOLD_MAX_ELEMENTS = 5000
STATIC_FOLD_OPS = {
    "Add", "Cast", "ConstantOfShape", "Equal", "Expand", "Greater", "Less",
    "Max", "Min", "Mul", "Neg", "Pad", "Reshape",
}
SAFE_BROADCAST_OPS = {
    "Greater", "Less", "Equal", "Add", "Sub", "Mul", "Div", "Where", "Max",
    "Min", "And", "Or", "Not", "Clip", "LessOrEqual", "GreaterOrEqual", "Sum",
}


# ---------------------------------------------------------------------------
# helpers (ported from galaxy artifact)
# ---------------------------------------------------------------------------
def initializer_param_count(init) -> int:
    if not init.dims:
        return 1
    return int(np.prod(init.dims))


def cleanup_unused_initializers(model):
    used = set()
    for node in model.graph.node:
        used.update(name for name in node.input if name)
    used.update(out.name for out in model.graph.output)
    removed = 0
    for init in list(model.graph.initializer):
        if init.name not in used:
            model.graph.initializer.remove(init)
            removed += 1
    return removed


def initializer_key(init):
    arr = numpy_helper.to_array(init)
    return arr.dtype.str, tuple(arr.shape), arr.tobytes()


def deduplicate_initializers(model):
    groups = defaultdict(list)
    for init in model.graph.initializer:
        groups[initializer_key(init)].append(init.name)

    replace = {}
    for names in groups.values():
        if len(names) <= 1:
            continue
        canonical = sorted(names, key=lambda value: (len(value), value))[0]
        for name in names:
            if name != canonical:
                replace[name] = canonical
    if not replace:
        return 0

    for node in model.graph.node:
        for idx, name in enumerate(node.input):
            if name in replace:
                node.input[idx] = replace[name]
    used = {name for node in model.graph.node for name in node.input if name}
    used.update(out.name for out in model.graph.output)
    kept = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    return len(replace)


def constant_tensor_attribute(node):
    if node.op_type != "Constant" or len(node.output) != 1:
        return None
    for attr in node.attribute:
        if attr.name == "value" and attr.HasField("t"):
            return attr
    return None


# ---------------------------------------------------------------------------
# pass 1: axis-broadcast compression
# ---------------------------------------------------------------------------
def compress_broadcast_axes(array):
    if array.ndim == 0 or array.size <= 1:
        return None
    compressed = array
    changed = False
    for axis, dim in enumerate(array.shape):
        if dim <= 1:
            continue
        first_slice = np.take(compressed, [0], axis=axis)
        if np.all(compressed == first_slice):
            compressed = first_slice
            changed = True
    if not changed or compressed.size >= array.size:
        return None
    return compressed


def compress_axis_broadcast_initializers(model) -> int:
    consumers = defaultdict(list)
    for node in model.graph.node:
        for name in node.input:
            consumers[name].append(node.op_type)
    graph_outputs = {out.name for out in model.graph.output}
    count = 0
    for init in model.graph.initializer:
        if init.name in graph_outputs:
            continue
        consumer_ops = set(consumers.get(init.name, []))
        if not consumer_ops or not consumer_ops <= SAFE_BROADCAST_OPS:
            continue
        array = numpy_helper.to_array(init)
        compressed = compress_broadcast_axes(array)
        if compressed is None:
            continue
        init.CopyFrom(numpy_helper.from_array(
            compressed.astype(array.dtype, copy=False), init.name))
        count += 1
    return count


def compress_axis_broadcast_constants(model) -> int:
    consumers = defaultdict(list)
    for node in model.graph.node:
        for name in node.input:
            consumers[name].append(node.op_type)
    graph_outputs = {out.name for out in model.graph.output}
    count = 0
    for node in model.graph.node:
        attr = constant_tensor_attribute(node)
        if attr is None or node.output[0] in graph_outputs:
            continue
        consumer_ops = set(consumers.get(node.output[0], []))
        if not consumer_ops or not consumer_ops <= SAFE_BROADCAST_OPS:
            continue
        array = numpy_helper.to_array(attr.t)
        compressed = compress_broadcast_axes(array)
        if compressed is None:
            continue
        attr.t.CopyFrom(numpy_helper.from_array(
            compressed.astype(array.dtype, copy=False), attr.t.name))
        count += 1
    return count


def pass_axis_broadcast(model) -> int:
    return (compress_axis_broadcast_initializers(model)
            + compress_axis_broadcast_constants(model))


# ---------------------------------------------------------------------------
# pass 2: Constant -> initializer, ConstantOfShape -> initializer
# ---------------------------------------------------------------------------
def convert_constants_to_initializers(model) -> int:
    graph_outputs = {out.name for out in model.graph.output}
    initializer_names = {init.name for init in model.graph.initializer}
    kept_nodes = []
    converted = 0
    for node in model.graph.node:
        attr = constant_tensor_attribute(node)
        if (attr is None or node.output[0] in graph_outputs
                or node.output[0] in initializer_names):
            kept_nodes.append(node)
            continue
        tensor = type(attr.t)()
        tensor.CopyFrom(attr.t)
        tensor.name = node.output[0]
        model.graph.initializer.append(tensor)
        initializer_names.add(tensor.name)
        converted += 1
    if converted:
        del model.graph.node[:]
        model.graph.node.extend(kept_nodes)
    return converted


def fold_constant_of_shape_to_initializers(model) -> int:
    graph_outputs = {out.name for out in model.graph.output}
    initializer_names = {init.name for init in model.graph.initializer}
    arrays = {init.name: numpy_helper.to_array(init)
              for init in model.graph.initializer}
    kept_nodes = []
    folded = 0
    for node in model.graph.node:
        if (node.op_type != "ConstantOfShape" or len(node.input) != 1
                or len(node.output) != 1 or node.output[0] in graph_outputs
                or node.output[0] in initializer_names):
            kept_nodes.append(node)
            continue
        shape_array = arrays.get(node.input[0])
        if (shape_array is None or shape_array.ndim != 1
                or shape_array.size == 0 or np.any(shape_array <= 0)):
            kept_nodes.append(node)
            continue
        value_array = None
        for attr in node.attribute:
            if attr.name == "value" and attr.HasField("t"):
                value_array = numpy_helper.to_array(attr.t)
                break
        if value_array is None or value_array.size != 1:
            kept_nodes.append(node)
            continue
        shape = tuple(int(value) for value in shape_array.tolist())
        folded_array = np.full(shape, value_array.reshape(-1)[0],
                               dtype=value_array.dtype)
        tensor = numpy_helper.from_array(folded_array, node.output[0])
        model.graph.initializer.append(tensor)
        initializer_names.add(tensor.name)
        folded += 1
    if folded:
        del model.graph.node[:]
        model.graph.node.extend(kept_nodes)
        cleanup_unused_initializers(model)
        deduplicate_initializers(model)
    return folded


def pass_constant_fold(model) -> int:
    converted = convert_constants_to_initializers(model)
    if converted:
        deduplicate_initializers(model)
    folded = fold_constant_of_shape_to_initializers(model)
    return converted + folded


# ---------------------------------------------------------------------------
# pass 3: bounded static-subgraph folding
# ---------------------------------------------------------------------------
def positive_shape_tuple(array):
    if array.ndim != 1 or array.size == 0 or np.any(array <= 0):
        return None
    return tuple(int(value) for value in array.tolist())


def node_int_attribute(node, name, default=None):
    for attr in node.attribute:
        if attr.name == name:
            return attr.i
    return default


def node_string_attribute(node, name, default=None):
    for attr in node.attribute:
        if attr.name == name:
            return (attr.s.decode("utf-8")
                    if isinstance(attr.s, (bytes, bytearray)) else attr.s)
    return default


def constant_of_shape_scalar(node):
    for attr in node.attribute:
        if attr.name == "value" and attr.HasField("t"):
            value = numpy_helper.to_array(attr.t)
            if value.size == 1:
                return value.reshape(-1)[0], value.dtype
            return None
    default = np.array(0, dtype=np.float32)
    return default.item(), default.dtype


def evaluate_static_node(node, arrays):
    values = [arrays.get(name) for name in node.input if name]
    if not values or any(value is None for value in values):
        return None
    try:
        if node.op_type == "Expand":
            if len(values) != 2:
                return None
            shape = positive_shape_tuple(values[1])
            if shape is None:
                return None
            return np.broadcast_to(values[0], shape).copy().astype(
                values[0].dtype, copy=False)
        if node.op_type == "Reshape":
            if len(values) < 2:
                return None
            shape = positive_shape_tuple(values[1])
            if shape is None:
                return None
            return np.reshape(values[0], shape).copy().astype(
                values[0].dtype, copy=False)
        if node.op_type == "Cast":
            if len(values) != 1:
                return None
            target_type = node_int_attribute(node, "to")
            if target_type is None:
                return None
            return values[0].astype(
                onnx.helper.tensor_dtype_to_np_dtype(int(target_type)))
        if node.op_type == "Equal" and len(values) == 2:
            return np.equal(values[0], values[1])
        if node.op_type == "Greater" and len(values) == 2:
            return np.greater(values[0], values[1])
        if node.op_type == "Less" and len(values) == 2:
            return np.less(values[0], values[1])
        if node.op_type == "Add" and len(values) >= 2:
            result = values[0]
            for value in values[1:]:
                result = np.add(result, value)
            return result.astype(result.dtype, copy=False)
        if node.op_type == "Mul" and len(values) >= 2:
            result = values[0]
            for value in values[1:]:
                result = np.multiply(result, value)
            return result.astype(result.dtype, copy=False)
        if node.op_type == "Neg" and len(values) == 1:
            return np.negative(values[0]).astype(values[0].dtype, copy=False)
        if node.op_type == "Max" and len(values) >= 2:
            result = values[0]
            for value in values[1:]:
                result = np.maximum(result, value)
            return result.astype(result.dtype, copy=False)
        if node.op_type == "Min" and len(values) >= 2:
            result = values[0]
            for value in values[1:]:
                result = np.minimum(result, value)
            return result.astype(result.dtype, copy=False)
        if node.op_type == "Pad":
            if (len(values) < 2
                    or node_string_attribute(node, "mode", "constant") != "constant"):
                return None
            data = values[0]
            pads = values[1].astype(np.int64).tolist()
            if len(pads) != 2 * data.ndim:
                return None
            pad_width = [(int(pads[idx]), int(pads[idx + data.ndim]))
                         for idx in range(data.ndim)]
            constant_value = 0
            if len(values) >= 3:
                if values[2].size != 1:
                    return None
                constant_value = values[2].reshape(-1)[0]
            return np.pad(data, pad_width, mode="constant",
                          constant_values=constant_value).astype(data.dtype, copy=False)
        if node.op_type == "ConstantOfShape":
            if len(values) != 1:
                return None
            shape = positive_shape_tuple(values[0])
            scalar = constant_of_shape_scalar(node)
            if shape is None or scalar is None:
                return None
            value, dtype = scalar
            return np.full(shape, value, dtype=dtype)
    except Exception:
        return None
    return None


def pass_static_fold(model) -> int:
    graph_outputs = {out.name for out in model.graph.output}
    arrays = {init.name: numpy_helper.to_array(init)
              for init in model.graph.initializer}
    initializer_names = set(arrays)
    folded_total = 0
    changed = True
    while changed:
        changed = False
        kept_nodes = []
        for node in model.graph.node:
            if (node.op_type not in STATIC_FOLD_OPS or len(node.output) != 1
                    or node.output[0] in graph_outputs
                    or node.output[0] in initializer_names):
                kept_nodes.append(node)
                continue
            input_names = [name for name in node.input if name]
            if not input_names or not all(name in arrays for name in input_names):
                kept_nodes.append(node)
                continue
            output_array = evaluate_static_node(node, arrays)
            if output_array is None or output_array.size > STATIC_FOLD_MAX_ELEMENTS:
                kept_nodes.append(node)
                continue
            output_name = node.output[0]
            model.graph.initializer.append(
                numpy_helper.from_array(output_array, output_name))
            arrays[output_name] = output_array
            initializer_names.add(output_name)
            folded_total += 1
            changed = True
        if changed:
            del model.graph.node[:]
            model.graph.node.extend(kept_nodes)
    if folded_total:
        cleanup_unused_initializers(model)
        deduplicate_initializers(model)
    return folded_total


PASSES = [
    ("axis_broadcast", pass_axis_broadcast),
    ("const_to_init", pass_constant_fold),
    ("static_fold", pass_static_fold),
]


# ---------------------------------------------------------------------------
# per-net audit & gate plumbing
# ---------------------------------------------------------------------------
def structural_guard(model) -> bool:
    """galaxy's audit guard: checker + clear value_info + strict shape inference."""
    try:
        onnx.checker.check_model(model)
        del model.graph.value_info[:]
        onnx.shape_inference.infer_shapes(model, strict_mode=True)
        return True
    except Exception:
        return False


def _md5(path: pathlib.Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def load_costs():
    return {int(k): v for k, v in json.load(open(COSTS)).items()}


def eligibility(n: int, costs) -> str | None:
    """Return a skip reason, or None if the task is eligible."""
    if n in SKIP_TASKS:
        return ("skip: task158 hidden-set fragile" if n == 158
                else "skip: gate-refused (local fp16 op gap)")
    best = BEST / f"task{n:03d}.onnx"
    sub = SUBMISSION / f"task{n:03d}.onnx"
    if not best.exists() or not sub.exists():
        return "skip: best/submission file missing"
    if _md5(best) != _md5(sub):
        return "skip: best differs from submission (unverified pending net)"
    if n not in costs or costs[n].get("cost") is None:
        return "skip: no baseline cost"
    return None


def run_task(n: int, costs) -> dict:
    result = {"task": n, "skipped": None, "passes": {}, "adopted": False,
              "gain": 0.0, "old_cost": None, "new_cost": None}
    reason = eligibility(n, costs)
    if reason:
        result["skipped"] = reason
        return result

    base_cost = costs[n]["cost"]
    result["old_cost"] = base_cost
    task = json.load(open(ROOT / "neurogolf-2026" / f"task{n:03d}.json"))
    cur_model = onnx.load(str(BEST / f"task{n:03d}.onnx"))
    cur_cost = base_cost

    for pass_name, pass_fn in PASSES:
        cand = onnx.ModelProto()
        cand.CopyFrom(cur_model)
        try:
            n_changed = pass_fn(cand)
        except Exception as exc:  # noqa: BLE001 - revert this pass
            result["passes"][pass_name] = f"error:{type(exc).__name__}"
            continue
        if not n_changed:
            result["passes"][pass_name] = "nochange"
            continue
        cand = build_final.prune_unused(cand)
        if not structural_guard(cand):
            result["passes"][pass_name] = "revert:guard_fail"
            continue
        try:
            r = scorer.evaluate(cand, task, run_examples=True)
        except Exception as exc:  # noqa: BLE001
            result["passes"][pass_name] = f"revert:eval_crash:{type(exc).__name__}"
            continue
        if not r.get("ready"):
            result["passes"][pass_name] = (
                f"revert:not_exact({(r.get('error') or 'wrong output')[:80]})")
            continue
        if r.get("cost") is None or r["cost"] >= cur_cost:
            result["passes"][pass_name] = (
                f"revert:not_cheaper({r.get('cost')}>={cur_cost})")
            continue
        result["passes"][pass_name] = f"keep({n_changed}x, {cur_cost}->{r['cost']})"
        cur_model = cand
        cur_cost = r["cost"]

    result["new_cost"] = cur_cost
    if cur_cost >= base_cost:
        return result

    TMPDIR.mkdir(exist_ok=True)
    cand_path = TMPDIR / f"task{n:03d}.exact-compress.onnx"
    onnx.save(cur_model, str(cand_path))
    proc = subprocess.run(
        [sys.executable, str(WORK / "gate.py"), "adopt", str(n), str(cand_path),
         "--tag", "exact-compress"],
        capture_output=True, text=True, timeout=300)
    try:
        verdict = json.loads(proc.stdout)
    except Exception:  # noqa: BLE001
        verdict = {"adopted": False,
                   "error": f"gate output unparsable: {proc.stdout[-200:]} {proc.stderr[-200:]}"}
    result["gate"] = verdict
    result["adopted"] = bool(verdict.get("adopted"))
    if result["adopted"]:
        result["gain"] = float(verdict.get("gain") or 0.0)
        result["new_cost"] = verdict.get("cost", cur_cost)
    try:
        cand_path.unlink()
    except OSError:
        pass
    return result


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    costs = load_costs()
    if argv[0] == "--all":
        eligible = sorted(
            (n for n in costs if eligibility(n, costs) is None),
            key=lambda n: -costs[n]["cost"])
        print(f"sweeping {len(eligible)} eligible tasks (cost desc)", flush=True)
        results = []
        with open(LOGFILE, "a") as log:
            for i, n in enumerate(eligible, 1):
                res = run_task(n, costs)
                results.append(res)
                log.write(json.dumps(res) + "\n")
                log.flush()
                touched = {k: v for k, v in res["passes"].items() if v != "nochange"}
                if res["adopted"]:
                    print(f"[{i}/{len(eligible)}] task{n:03d} ADOPTED "
                          f"gain +{res['gain']:.4f} ({res['old_cost']:.0f}->"
                          f"{res['new_cost']:.0f}) {touched}", flush=True)
                elif touched:
                    print(f"[{i}/{len(eligible)}] task{n:03d} no-adopt {touched}",
                          flush=True)
                elif i % 25 == 0:
                    print(f"[{i}/{len(eligible)}] ...task{n:03d} untouched", flush=True)
        adopted = [r for r in results if r["adopted"]]
        total_gain = sum(r["gain"] for r in adopted)
        adopted.sort(key=lambda r: -r["gain"])
        print("\n=== exact-compress sweep summary ===")
        print(f"eligible: {len(eligible)}  adopted: {len(adopted)}  "
              f"total gain: +{total_gain:.4f} pts")
        for r in adopted[:10]:
            print(f"  task{r['task']:03d}: +{r['gain']:.4f} "
                  f"({r['old_cost']:.0f} -> {r['new_cost']:.0f}) "
                  f"{ {k: v for k, v in r['passes'].items() if v.startswith('keep')} }")
        return 0
    n = int(argv[0])
    res = run_task(n, costs)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Byte-exact local re-implementation of the official NeuroGolf 2026 scorer.

Every function here is ported faithfully from the competition's
`neurogolf_utils.py` (validator/scorer), with the only changes being the
removal of its IPython/matplotlib/onnx_tool dependencies (we don't render).

The scoring contract we must match exactly:
  * Grids are one-hot encoded to a FLOAT (1, 10, 30, 30) tensor.
  * The network output is thresholded with `> 0.0`.
  * Correct iff the thresholded array == one-hot(expected) via np.array_equal.
  * cost = params + memory (bytes); points = max(1, 25 - ln(max(1, cost))).
  * params = sum of initializer/sparse_initializer/Constant-node element counts.
  * memory = sum over intermediate tensors of (num_elements * dtype_itemsize),
    EXCLUDING the `input` and `output` tensors and all initializers, where the
    per-tensor element count is the max of the statically-inferred shape and the
    shapes observed in the onnxruntime profiler trace.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import traceback

import numpy as np
import onnx
import onnxruntime

# ---------------------------------------------------------------------------
# Constants (mirror neurogolf_utils)
# ---------------------------------------------------------------------------
BATCH_SIZE, CHANNELS, HEIGHT, WIDTH = 1, 10, 30, 30
GRID_SHAPE = [BATCH_SIZE, CHANNELS, HEIGHT, WIDTH]
DATA_TYPE = onnx.TensorProto.FLOAT
IR_VERSION = 10
OPSET_IMPORTS = [onnx.helper.make_opsetid("", 10)]
EXCLUDED_OP_TYPES = ["LOOP", "SCAN", "NONZERO", "UNIQUE", "SCRIPT", "FUNCTION", "COMPRESS"]
FILESIZE_LIMIT_IN_BYTES = 1.44 * 1024 * 1024

# The 12-entry ARC palette (0-9 are real colors; 10 = "no color", 11 = error).
COLORS = [
    (0, 0, 0), (30, 147, 255), (250, 61, 49), (78, 204, 48), (255, 221, 0),
    (153, 153, 153), (229, 59, 163), (255, 133, 28), (136, 216, 241),
    (147, 17, 49), (240, 240, 240), (146, 117, 86),
]


# ---------------------------------------------------------------------------
# Grid <-> tensor conversion (ported verbatim)
# ---------------------------------------------------------------------------
def convert_to_numpy(example):
    benchmark = {}
    example_shape = (1, CHANNELS, HEIGHT, WIDTH)
    for mode in ["input", "output"]:
        benchmark[mode] = np.zeros(example_shape, dtype=np.float32)
        grid = example[mode]
        if max(len(grid), len(grid[0])) > 30:
            return None
        for r, _ in enumerate(grid):
            for c, color in enumerate(grid[r]):
                benchmark[mode][0][color][r][c] = 1.0
    return benchmark


def convert_from_numpy(benchmark):
    example = []
    _, channels, height, width = benchmark.shape
    for row in range(height):
        cells = []
        for col in range(width):
            colors = [c for c in range(channels) if benchmark[0][c][row][col] == 1]
            cells.append(colors[0] if len(colors) == 1 else (11 if colors else 10))
        while cells and cells[-1] == 10:
            cells.pop(-1)
        example.append(cells)
    while example and not example[-1]:
        example.pop(-1)
    return example


def run_network(session, benchmark_input):
    result = session.run(["output"], {"input": benchmark_input})
    return (result[0] > 0.0).astype(float)


# ---------------------------------------------------------------------------
# Parameter & memory accounting (ported verbatim)
# ---------------------------------------------------------------------------
def calculate_params(model):
    params = 0
    for init in model.graph.initializer:
        if any(d <= 0 for d in init.dims):
            return None
        params += math.prod(init.dims)
    for sparse_init in model.graph.sparse_initializer:
        if any(d <= 0 for d in sparse_init.values.dims):
            return None
        params += math.prod(sparse_init.values.dims)
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name == "value":
                if any(d <= 0 for d in attr.t.dims):
                    return None
                params += math.prod(attr.t.dims)
            elif attr.name == "sparse_value":
                if any(d <= 0 for d in attr.sparse_tensor.values.dims):
                    return None
                params += math.prod(attr.sparse_tensor.values.dims)
            elif attr.name == "value_floats":
                params += len(attr.floats)
            elif attr.name == "value_ints":
                params += len(attr.ints)
            elif attr.name == "value_strings":
                params += len(attr.strings)
    return params


def calculate_memory(model, trace_path):
    onnx.checker.check_model(model, full_check=True)
    graph = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    if len(graph.input) > 1 or len(graph.output) > 1:
        return None
    init_names = {init.name for init in graph.initializer}
    init_names.update(init.values.name for init in graph.sparse_initializer)
    io_names = {t.name for t in list(graph.input) + list(graph.output)}
    if io_names.intersection(init_names):
        return None
    if model.functions:
        return None
    for opset in model.opset_import:
        if opset.domain not in {"", "ai.onnx"}:
            return None
    node_outputs = {}
    tensor_names = set()
    for node in graph.node:
        for attr in node.attribute:
            if attr.type in [onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS]:
                return None
        node_outputs[node.name] = list(node.output)
        for output_name in node.output:
            if output_name:
                tensor_names.add(output_name)
    tensor_memory = {}
    tensor_dtypes = {}
    tensor_map = {
        t.name: t for t in list(graph.input) + list(graph.value_info) + list(graph.output)
    }
    tensor_names.update(tensor_map.keys())
    for tensor_name in tensor_names:
        item = tensor_map.get(tensor_name)
        if not item:
            return None
        if item.type.HasField("sequence_type"):
            return None
        if not item.type.HasField("tensor_type"):
            continue
        tensor_type = item.type.tensor_type
        if not tensor_type.HasField("shape"):
            return None
        num_elements = 1
        for dim in tensor_type.shape.dim:
            if dim.HasField("dim_param"):
                return None
            if not dim.HasField("dim_value"):
                return None
            if dim.dim_value <= 0:
                return None
            num_elements *= dim.dim_value
        if tensor_name in ["input", "output"]:
            continue
        np_dtype = onnx.helper.tensor_dtype_to_np_dtype(tensor_type.elem_type)
        tensor_memory[tensor_name] = num_elements * np.dtype(np_dtype).itemsize
        tensor_dtypes[tensor_name] = np_dtype

    # Defensive uniqueness check.
    seen = set()
    for item in list(graph.input) + list(graph.value_info) + list(graph.output):
        if item.name in seen:
            return None
        seen.add(item.name)
    for node in graph.node:
        for output_name in node.output:
            if output_name and output_name != "output":
                item = tensor_map.get(output_name)
                if item is None or not item.type.HasField("tensor_type"):
                    return None

    # Refine with the ONNX Runtime profiler's observed shapes (max).
    with open(trace_path, "r") as f:
        trace_data = json.load(f)
    for event in trace_data:
        if event.get("cat") != "Node" or "args" not in event:
            continue
        if "output_type_shape" not in event["args"]:
            continue
        node_name = event.get("name").replace("_kernel_time", "")
        if node_name not in node_outputs:
            continue
        for i, shape_dict in enumerate(event["args"]["output_type_shape"]):
            if i >= len(node_outputs[node_name]):
                continue
            output_name = node_outputs[node_name][i]
            if output_name not in tensor_dtypes:
                continue
            itemsize = np.dtype(tensor_dtypes[output_name]).itemsize
            mem = itemsize * sum(math.prod(dims) for dims in shape_dict.values())
            tensor_memory[output_name] = max(tensor_memory[output_name], mem)
    return sum(tensor_memory.values())


# ---------------------------------------------------------------------------
# Sanitization & op-type gate (ported verbatim)
# ---------------------------------------------------------------------------
def sanitize_model(model):
    for node in model.graph.node:
        node.name = node.output[0]
        if "kernel_time" in node.output[0]:
            return None

    name_map, counter = {}, 0

    def get_safe_name(old_name):
        nonlocal counter
        if not old_name or old_name in ["input", "output"]:
            return old_name
        if old_name not in name_map:
            name_map[old_name] = f"safe_name_{counter}"
            counter += 1
        return name_map[old_name]

    for inp in model.graph.input:
        inp.name = get_safe_name(inp.name)
    for init in model.graph.initializer:
        init.name = get_safe_name(init.name)
    for node in model.graph.node:
        for i in range(len(node.input)):
            node.input[i] = get_safe_name(node.input[i])
        for i in range(len(node.output)):
            node.output[i] = get_safe_name(node.output[i])
        if len(node.output) > 0 and node.output[0]:
            node.name = node.output[0]
    for out in model.graph.output:
        out.name = get_safe_name(out.name)
    for vi in model.graph.value_info:
        vi.name = get_safe_name(vi.name)
    for node in model.graph.node:
        node.name = node.output[0]
    return model


def score_network(sanitized, trace_path):
    for node in sanitized.graph.node:
        if node.op_type.upper() in EXCLUDED_OP_TYPES:
            return None, None, f"Op type {node.op_type} is not permitted."
        if "Sequence" in node.op_type:
            return None, None, f"Op type {node.op_type} is not permitted."
    try:
        memory = calculate_memory(sanitized, trace_path)
    except Exception as e:  # noqa: BLE001
        return None, None, f"Memory could not be measured: {e}"
    params = calculate_params(sanitized)
    return memory, params, None


def verify_subset(session, example_subset):
    right, wrong, expected, error = 0, 0, None, ""
    for example in example_subset:
        benchmark = convert_to_numpy(example)
        if not benchmark:
            continue
        try:
            user_output = run_network(session, benchmark["input"])
            if np.array_equal(user_output, benchmark["output"]):
                right += 1
            else:
                expected = example
                wrong += 1
        except Exception:  # noqa: BLE001 - mirror validator: count runtime errors as wrong
            error = traceback.format_exc()
            wrong += 1
    return right, wrong, expected, error


# ---------------------------------------------------------------------------
# Top-level helpers used by the GUI backend
# ---------------------------------------------------------------------------
def _profiled_session(model_bytes):
    """Create a profiled, optimization-disabled session from sanitized bytes.

    Returns (session, sanitized_model) or raises.
    """
    sanitized = sanitize_model(onnx.load_model_from_string(model_bytes))
    if sanitized is None:
        raise ValueError("Tensor name contains the reserved string 'kernel_time'.")
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 4   # FATAL only: silence cosmetic Removing-initializer / EndProfiling noise
    options.enable_profiling = True
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1   # avoid thread explosion under concurrency
    options.inter_op_num_threads = 1
    tmpdir = tempfile.mkdtemp(prefix="neurogolf_prof_")
    options.profile_file_prefix = os.path.join(tmpdir, "prof")
    session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options)
    return session, sanitized, tmpdir


def evaluate(model, examples, *, run_examples=True):
    """Full evaluation mirroring `neurogolf_utils.verify_network`.

    `model` is an onnx.ModelProto, `examples` a dict with 'train'/'test'/'arc-gen'.
    Returns a dict with correctness counts, params, memory, points, readiness.
    """
    result = {
        "ok": False,
        "error": None,
        "filesize": None,
        "arc_agi": None,
        "arc_gen": None,
        "params": None,
        "memory": None,
        "cost": None,
        "points": None,
        "ready": False,
        "first_failure": None,
    }
    model_bytes = model.SerializeToString()
    result["filesize"] = len(model_bytes)
    if len(model_bytes) > FILESIZE_LIMIT_IN_BYTES:
        result["error"] = (
            f"Filesize {len(model_bytes)} exceeds limit "
            f"{int(FILESIZE_LIMIT_IN_BYTES)} bytes."
        )
        return result

    session = sanitized = tmpdir = None
    try:
        session, sanitized, tmpdir = _profiled_session(model_bytes)
    except Exception as e:  # noqa: BLE001
        result["error"] = f"Unable to load ONNX model: {e}"
        _cleanup(tmpdir)
        return result

    first_failure = None
    if run_examples:
        agi = examples.get("train", []) + examples.get("test", [])
        gen = examples.get("arc-gen", [])
        ar, aw, aexp, aerr = verify_subset(session, agi)
        gr, gw, gexp, gerr = verify_subset(session, gen)
        result["arc_agi"] = {"right": ar, "wrong": aw}
        result["arc_gen"] = {"right": gr, "wrong": gw}
        first_failure = aexp if aexp is not None else gexp
        if aerr or gerr:
            result["error"] = (aerr or gerr).strip().splitlines()[-1]
    else:
        # Still need one inference so the profiler trace carries node shapes.
        dummy = np.zeros((1, CHANNELS, HEIGHT, WIDTH), dtype=np.float32)
        try:
            session.run(["output"], {"input": dummy})
        except Exception as e:  # noqa: BLE001
            result["error"] = f"Inference failed: {e}"

    trace_path = session.end_profiling()
    memory, params, score_err = score_network(sanitized, trace_path)
    _cleanup(tmpdir)

    result["memory"] = memory
    result["params"] = params
    if score_err and not result["error"]:
        result["error"] = score_err
    if memory is None or params is None:
        if not result["error"]:
            result["error"] = "Network performance could not be measured."
        return result
    if memory < 0 or params < 0:
        result["error"] = "Network performance could not be measured (negative cost)."
        return result

    cost = memory + params
    result["cost"] = cost
    result["points"] = max(1.0, 25.0 - math.log(max(1.0, cost)))
    result["ok"] = True

    if run_examples:
        total_wrong = result["arc_agi"]["wrong"] + result["arc_gen"]["wrong"]
        result["ready"] = total_wrong == 0 and not result["error"]
        if first_failure is not None:
            result["first_failure"] = first_failure
    return result


def run_single(model, input_grid):
    """Run the model on one input grid; return the decoded predicted grid.

    Used by the GUI's per-example 'Run' preview. Does not score.
    """
    sanitized = sanitize_model(onnx.load_model_from_string(model.SerializeToString()))
    if sanitized is None:
        raise ValueError("Tensor name contains the reserved string 'kernel_time'.")
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 4   # FATAL only: silence cosmetic Removing-initializer noise
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(sanitized.SerializeToString(), options)
    benchmark = convert_to_numpy({"input": input_grid, "output": input_grid})
    if benchmark is None:
        raise ValueError("Input grid exceeds 30x30.")
    out = run_network(session, benchmark["input"])
    return convert_from_numpy(out)


def _cleanup(tmpdir):
    if not tmpdir:
        return
    try:
        for fn in os.listdir(tmpdir):
            os.remove(os.path.join(tmpdir, fn))
        os.rmdir(tmpdir)
    except OSError:
        pass

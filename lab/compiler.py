"""Compile a NeuroGolf Lab graph spec (JSON) into an onnx.ModelProto.

Graph spec contract
-------------------
{
  "task": 10,
  "nodes": [
    {"id": "in",   "kind": "input"},
    {"id": "W",    "kind": "constant",
                   "tensor": {"dtype": "FLOAT", "dims": [10,10,1,1], "values": [...]}},
    {"id": "conv", "kind": "op", "op": "Conv",
                   "inputs": ["in", "W"],
                   "attrs": {"kernel_shape": [1,1], "pads": [0,0,0,0]}},
    {"id": "out",  "kind": "output", "inputs": ["conv"]}
  ],
  "positions": {"conv": {"x": 100, "y": 200}, ...}   # editor layout, ignored here
}

Rules (cost-optimal, matching the official scorer's accounting):
  * 'constant' nodes compile to graph INITIALIZERS (params only, memory-free) --
    never ONNX Constant nodes (whose outputs would count as memory).
  * Edges reference producing node ids. The input node always yields tensor
    "input"; the output node names the graph output "output".
  * The tensor feeding the output node is RENAMED to "output" (memory-excluded)
    when it is an op-node output of dtype FLOAT; otherwise a Cast-to-FLOAT to
    "output" is inserted (so the graph output is always FLOAT (1,10,30,30)).
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import onnx
from onnx import helper

_HERE = pathlib.Path(__file__).resolve().parent
GRID_SHAPE = [1, 10, 30, 30]

with open(_HERE / "ops.json") as _f:
    REGISTRY = json.load(_f)

OPS = {o["op"]: o for o in REGISTRY["ops"]}
DTYPE_ENUM = {d["name"]: d["value"] for d in REGISTRY["dtypes"]}
ENUM_DTYPE = {v: k for k, v in DTYPE_ENUM.items()}
# onnx TensorProto enum values we rely on.
FLOAT = onnx.TensorProto.FLOAT


class CompileError(Exception):
    """Raised for spec-level problems with a human-readable message."""


# ---------------------------------------------------------------------------
def _node_kind(node):
    if node.get("kind"):
        return node["kind"]
    op = node.get("op", "")
    if op == "Input":
        return "input"
    if op == "Output":
        return "output"
    if op == "Constant":
        return "constant"
    return "op"


def _convert_attr(name, value, atype):
    try:
        if atype == "int" or atype == "dtype":
            return int(value)
        if atype == "ints":
            return [int(v) for v in value]
        if atype == "float":
            return float(value)
        if atype == "floats":
            return [float(v) for v in value]
        if atype == "string":
            return str(value)
    except (TypeError, ValueError) as e:
        raise CompileError(f"Attribute '{name}' has an invalid value {value!r}: {e}")
    raise CompileError(f"Attribute '{name}' has unknown type '{atype}'.")


def _build_initializer(node):
    spec = node.get("tensor") or {}
    dtype_name = spec.get("dtype", "FLOAT")
    if dtype_name not in DTYPE_ENUM:
        raise CompileError(f"Constant '{node['id']}' has unknown dtype '{dtype_name}'.")
    dims = [int(d) for d in spec.get("dims", [])]
    values = spec.get("values", [])
    expected = 1
    for d in dims:
        expected *= d
    if len(values) != expected:
        raise CompileError(
            f"Constant '{node['id']}' expects {expected} value(s) for dims {dims}, "
            f"got {len(values)}."
        )
    enum = DTYPE_ENUM[dtype_name]
    np_dtype = onnx.helper.tensor_dtype_to_np_dtype(enum)
    try:
        flat = np.array(values, dtype=np_dtype).reshape(-1)
    except (TypeError, ValueError) as e:
        raise CompileError(f"Constant '{node['id']}' values not coercible to {dtype_name}: {e}")
    return helper.make_tensor(node["id"], enum, dims, flat.tolist())


def _propagate_dtype(node, in_dtypes):
    rule = OPS[node["op"]].get("out_dtype", "input0")
    if rule == "bool":
        return "BOOL"
    if rule == "int64":
        return "INT64"
    if rule == "float":
        return "FLOAT"
    if rule == "cast":
        to = int(node.get("attrs", {}).get("to", FLOAT))
        return ENUM_DTYPE.get(to, "FLOAT")
    if rule == "where":
        return in_dtypes[1] if len(in_dtypes) > 1 else "FLOAT"
    # input0 (type-preserving)
    return in_dtypes[0] if in_dtypes else "FLOAT"


# ---------------------------------------------------------------------------
def compile_graph(spec):
    """Return an onnx.ModelProto for `spec`, or raise CompileError."""
    nodes = spec.get("nodes", [])
    if not nodes:
        raise CompileError("Graph is empty.")

    by_id = {}
    for n in nodes:
        nid = n.get("id")
        if not nid:
            raise CompileError("Every node needs an 'id'.")
        if nid in by_id:
            raise CompileError(f"Duplicate node id '{nid}'.")
        if nid == "output":
            raise CompileError("Node id 'output' is reserved.")
        by_id[nid] = n

    kinds = {nid: _node_kind(n) for nid, n in by_id.items()}
    inputs = [nid for nid, k in kinds.items() if k == "input"]
    outputs = [nid for nid, k in kinds.items() if k == "output"]
    if len(inputs) != 1:
        raise CompileError(f"Graph must have exactly one Input node (found {len(inputs)}).")
    if len(outputs) != 1:
        raise CompileError(f"Graph must have exactly one Output node (found {len(outputs)}).")
    input_id, output_id = inputs[0], outputs[0]

    # tensor_name(nodeid): what ONNX tensor a node produces.
    def tensor_name(nid):
        return "input" if nid == input_id else nid

    # Validate op nodes against the registry and resolve references.
    for nid, n in by_id.items():
        k = kinds[nid]
        if k == "op":
            if n.get("op") not in OPS:
                raise CompileError(f"Node '{nid}' uses unknown op '{n.get('op')}'.")
        for ref in n.get("inputs", []) or []:
            if ref in ("", None):
                continue
            if ref not in by_id:
                raise CompileError(f"Node '{nid}' references unknown node '{ref}'.")
            if kinds[ref] == "output":
                raise CompileError(f"Node '{nid}' cannot consume the Output node.")

    out_node = by_id[output_id]
    src_refs = [r for r in (out_node.get("inputs", []) or []) if r not in ("", None)]
    if len(src_refs) != 1:
        raise CompileError("Output node must have exactly one input.")
    src_id = src_refs[0]

    # ---- Topologically order the op nodes (constants are initializers) -----
    op_ids = [nid for nid, k in kinds.items() if k == "op"]
    ready = set(["input"]) | {nid for nid, k in kinds.items() if k == "constant"}
    ready.add(input_id)
    remaining = list(op_ids)
    ordered = []
    progress = True
    while remaining and progress:
        progress = False
        still = []
        for nid in remaining:
            deps = [r for r in (by_id[nid].get("inputs", []) or []) if r not in ("", None)]
            if all(d in ready or d == input_id for d in deps):
                ordered.append(nid)
                ready.add(nid)
                progress = True
            else:
                still.append(nid)
        remaining = still
    if remaining:
        raise CompileError(f"Graph has a cycle or unreachable nodes: {remaining}")

    # ---- dtype propagation (keyed by node id) ------------------------------
    dtype_of = {input_id: "FLOAT", "input": "FLOAT"}
    for nid, n in by_id.items():
        if kinds[nid] == "constant":
            dtype_of[nid] = (n.get("tensor") or {}).get("dtype", "FLOAT")
    for nid in ordered:
        n = by_id[nid]
        in_ids = [r for r in (n.get("inputs", []) or []) if r not in ("", None)]
        in_dtypes = [dtype_of.get(r, "FLOAT") for r in in_ids]
        dtype_of[nid] = _propagate_dtype(n, in_dtypes)

    # ---- decide how the output tensor is produced --------------------------
    rename_src = kinds[src_id] == "op" and dtype_of.get(src_id) == "FLOAT"
    out_tensor_of = dict()  # nodeid -> produced tensor name (op nodes only)
    for nid in ordered:
        out_tensor_of[nid] = tensor_name(nid)
    if rename_src:
        out_tensor_of[src_id] = "output"

    def resolve(ref):
        if ref in ("", None):
            return ""
        if ref == input_id:
            return "input"
        if ref in out_tensor_of:
            return out_tensor_of[ref]
        return tensor_name(ref)  # constant

    # ---- build initializers -------------------------------------------------
    initializers = []
    for nid, n in by_id.items():
        if kinds[nid] == "constant":
            initializers.append(_build_initializer(n))

    # ---- build onnx nodes ---------------------------------------------------
    onnx_nodes = []
    for nid in ordered:
        n = by_id[nid]
        op = n["op"]
        spec_op = OPS[op]
        node_inputs = [resolve(r) for r in (n.get("inputs", []) or [])]
        attrs = {}
        provided = n.get("attrs", {}) or {}
        for a in spec_op.get("attrs", []):
            aname = a["name"]
            val = provided.get(aname, a.get("default"))
            if val is None:
                continue
            attrs[aname] = _convert_attr(aname, val, a["type"])
        out_name = out_tensor_of[nid]
        onnx_nodes.append(helper.make_node(op, node_inputs, [out_name], name=nid, **attrs))

    # ---- ensure a FLOAT "output" tensor exists -----------------------------
    if not rename_src:
        src_tensor = resolve(src_id)
        onnx_nodes.append(
            helper.make_node("Cast", [src_tensor], ["output"], name="__to_output__", to=FLOAT)
        )

    # ---- assemble graph & model --------------------------------------------
    x = helper.make_tensor_value_info("input", FLOAT, GRID_SHAPE)
    y = helper.make_tensor_value_info("output", FLOAT, GRID_SHAPE)
    graph = helper.make_graph(onnx_nodes, "neurogolf", [x], [y], initializers)
    model = helper.make_model(
        graph, ir_version=10, opset_imports=[helper.make_opsetid("", 10)]
    )
    return model


def compile_to_bytes(spec):
    return compile_graph(spec).SerializeToString()

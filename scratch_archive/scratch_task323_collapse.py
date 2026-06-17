"""task323 ONE-HOT COLLAPSE (bool-Concat-mask variant) -- was 4532.
Tail: out13_b[1,10,13,13] bool = Concat(out0_b, zero*, out5_b, *, out8_b, *) -> Pad -> output.
Active channels: 0=out0_b(background=Not(out5 OR out8)), 5=out5_b(Conv-stamp of color-8),
8=out8_b(input ch8). zero_b channels are always-false. Output is ALWAYS 13x13 (fixed), colors
{0,5,8}; out5_b & out8_b are mutually exclusive (net validity), so every cell is exactly one of
{0,5,8} -> NO all-off cells. Collapse: value_u8 = 5*out5_b + 8*out8_b in {0,5,8}; Pad to
[1,1,30,30] with sentinel 100 (NOT in palette[0..9]); Equal(palette) -> output (FREE).
Removes the [1,10,13,13] bool one-hot (1690B) + dead out0_b/zero_b/nonzero_b chains; adds a
[1,1,13,13] u8 value plane + [1,1,30,30] u8 pad (900B). u8 Mul/Add need opset>=14 -> bump 13->14
(grader-accepted). Byte-exact: pad band Equal(100,palette)=empty == old bool-Pad 0; in-box value
re-onehot is identical. Hidden-safe: function-preserving (same fixed box, same color logic)."""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build():
    m = onnx.load("work/best/task323.onnx")
    g = m.graph
    # bump opset 13 -> 14 for u8 Mul/Add
    for op in m.opset_import:
        if op.domain in ("", "ai.onnx") and op.version < 14:
            op.version = 14

    prod = {o: nd for nd in g.node for o in nd.output}
    vit = {vi.name: vi for vi in g.value_info}

    pad = next(nd for nd in g.node if nd.op_type == "Pad" and nd.output[0] == "output")
    onehot = pad.input[0]                       # out13_b [1,10,13,13] bool
    pads_in = pad.input[1]                       # spatial pads init
    concat = prod[onehot]
    assert concat.op_type == "Concat"
    # value-plane masks (already in the graph)
    out5, out8 = "out5_b", "out8_b"
    vs = [d.dim_value for d in vit[out8].type.tensor_type.shape.dim]  # [1,1,13,13]

    # consts: weights 5,8 (u8), sentinel 100 (u8), palette [0..9] (u8 [1,10,1,1])
    g.initializer.append(numpy_helper.from_array(np.array(5, np.uint8), "u_w5"))
    g.initializer.append(numpy_helper.from_array(np.array(8, np.uint8), "u_w8"))
    g.initializer.append(numpy_helper.from_array(np.array(100, np.uint8), "u_sent"))
    g.initializer.append(numpy_helper.from_array(
        np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "u_pal"))

    new_nodes = [
        helper.make_node("Cast", [out5], ["c5u"], to=TensorProto.UINT8),
        helper.make_node("Cast", [out8], ["c8u"], to=TensorProto.UINT8),
        helper.make_node("Mul", ["c5u", "u_w5"], ["v5"]),
        helper.make_node("Mul", ["c8u", "u_w8"], ["v8"]),
        helper.make_node("Add", ["v5", "v8"], ["valu"]),
        helper.make_node("Pad", ["valu", pads_in, "u_sent"], ["valp"], mode="constant"),
        helper.make_node("Equal", ["valp", "u_pal"], ["output"]),
    ]

    # reachability prune from "output": keep only nodes that feed it
    keep_nodes = list(g.node) + new_nodes
    keep_nodes = [n for n in keep_nodes if n is not pad and n is not concat]
    byout = {o: nd for nd in keep_nodes for o in nd.output}
    inits = {i.name for i in g.initializer}
    ins = {i.name for i in g.input}
    need = set(["output"])
    stack = ["output"]
    while stack:
        nm = stack.pop()
        nd = byout.get(nm)
        if not nd:
            continue
        for i in nd.input:
            if i and i not in need:
                need.add(i)
                stack.append(i)
    live = [nd for nd in keep_nodes if any(o in need for o in nd.output)]
    g.ClearField("node")
    g.node.extend(live)

    # value_info: drop pruned tensors, add new u8 planes
    live_outs = {o for nd in live for o in nd.output}
    vis = [vi for vi in g.value_info if vi.name in live_outs and vi.name != "output"]
    g.ClearField("value_info")
    g.value_info.extend(vis)
    g.value_info.append(helper.make_tensor_value_info("c5u", TensorProto.UINT8, vs))
    g.value_info.append(helper.make_tensor_value_info("c8u", TensorProto.UINT8, vs))
    g.value_info.append(helper.make_tensor_value_info("v5", TensorProto.UINT8, vs))
    g.value_info.append(helper.make_tensor_value_info("v8", TensorProto.UINT8, vs))
    g.value_info.append(helper.make_tensor_value_info("valu", TensorProto.UINT8, vs))
    g.value_info.append(helper.make_tensor_value_info("valp", TensorProto.UINT8, [1, 1, 30, 30]))
    # drop dead initializers (palette etc kept; prune truly unused to be tidy)
    used = {i for nd in live for i in nd.input}
    g.ClearField("initializer")
    for it in [i for i in inits]:
        pass
    # rebuild initializer list keeping only used ones
    m2 = onnx.load("work/best/task323.onnx")
    keepinit = [i for i in m2.graph.initializer if i.name in used]
    keepinit += [numpy_helper.from_array(np.array(5, np.uint8), "u_w5"),
                 numpy_helper.from_array(np.array(8, np.uint8), "u_w8"),
                 numpy_helper.from_array(np.array(100, np.uint8), "u_sent"),
                 numpy_helper.from_array(np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "u_pal")]
    g.initializer.extend(keepinit)
    return m


def onehot(grid):
    a = np.asarray(grid); H, W = a.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(min(H, 30)):
        for c in range(min(W, 30)):
            x[0, a[r, c], r, c] = 1.0
    return x


def main():
    m = build()
    onnx.checker.check_model(m)
    out = "/tmp/ng/task323_collapse.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task323.json"))
    exs = t["train"] + t["test"] + t.get("arc-gen", [])
    bad = ev = 0
    for k, ex in enumerate(exs):
        gi = np.asarray(ex["input"]); go = np.asarray(ex["output"])
        if max(go.shape) > 30:
            continue
        ev += 1
        y = sess.run(None, {"input": onehot(gi)})[0]
        if not np.array_equal(y > 0, onehot(go) > 0):
            bad += 1
            if bad <= 3:
                print("MISMATCH ex", k, gi.shape, "->", go.shape)
    print(f"onnxruntime exact: {ev - bad}/{ev} ({len(exs)} total)")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory") if k in r})


if __name__ == "__main__":
    main()

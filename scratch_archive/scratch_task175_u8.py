"""task175 u8 value-tail + NaN->sentinel golf (was 6751). Closed-form diagonal band fill.

LOCKED f16 (negative/fractional Div/Floor closed-form chain): t18=Sub(t14,2) in[-1,5], t19 in
[-1,19], t20=Div in[-0.2,3.4] FRACTIONAL, t21=Floor in[-1,3], t22 in[-6,18]. Also t10/t11 Einsum
input-coupling. The VALUE TAIL is u8-safe ints: t23=Sub(t19,t22) in[0,8] (produced from negatives
so f16 -> INSERT t23u=Cast->u8), t24=Add(t23u,1) in[1,9], t25=Concat(t24,t14u), t26=Gather in[1,9],
t27=Pad(t26, NaN) [30,30] 1800B. NaN pad sentinel -> swap u8 100 (Equal(100,pal[0..9])=false,
byte-identical; t26 in[1,9] never 0). t14=Cast(t13->f16) is DUAL-USE (t18 needs f16 negative branch)
-> SPLIT: keep t14 f16, add t14u=Cast(t13->u8) for the Concat. i7->u8(1), i8->u8(100), i3->u8 pal.
t27 1800->900 + t26 882->441 + small. 266/266 byte-exact.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8


def build():
    m = onnx.load("work/best/task175.onnx")
    g = m.graph
    new_nodes = []
    for nd in g.node:
        out = nd.output[0]
        if out == "t14":           # keep f16 t14 for the locked t18 Sub; add u8 sibling
            new_nodes.append(nd)
            new_nodes.append(helper.make_node("Cast", ["t13"], ["t14u"], to=U8))
            continue
        if out == "t23":
            new_nodes.append(nd)
            new_nodes.append(helper.make_node("Cast", ["t23"], ["t23u"], to=U8))
            continue
        if out == "t24":           # Add(t23,i7) -> Add(t23u,i7)
            nd.input[:] = ["t23u", "i7"]
            new_nodes.append(nd)
            continue
        if out == "t25":           # Concat(t24,t14) -> Concat(t24,t14u)
            nd.input[:] = ["t24", "t14u"]
            new_nodes.append(nd)
            continue
        new_nodes.append(nd)
    g.ClearField("node")
    g.node.extend(new_nodes)

    keep = []
    for ini in g.initializer:
        if ini.name == "i7":
            keep.append(helper.make_tensor("i7", U8, list(ini.dims), [1]))
        elif ini.name == "i8":
            keep.append(helper.make_tensor("i8", U8, list(ini.dims), [100]))   # NaN -> u8 sentinel
        elif ini.name == "i3":
            keep.append(helper.make_tensor("i3", U8, [1, 10, 1, 1], list(range(0, 10))))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    u8set = {"t24", "t25", "t26", "t27"}
    for vi in g.value_info:
        if vi.name in u8set:
            vi.type.tensor_type.elem_type = U8
    g.value_info.append(helper.make_tensor_value_info("t14u", U8, [1]))
    g.value_info.append(helper.make_tensor_value_info("t23u", U8, [15]))
    return m


def onehot(grid):
    g = np.asarray(grid)
    H, W = g.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(min(H, 30)):
        for c in range(min(W, 30)):
            x[0, g[r, c], r, c] = 1.0
    return x


def main():
    m = build()
    onnx.checker.check_model(m)
    onnx.save(m, "/tmp/ng/task175_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task175_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task175.json"))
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
                print("MISMATCH ex", k, "shape", gi.shape, "->", go.shape)
    print(f"onnxruntime exact: {ev - bad}/{ev} evaluable ({len(exs)} total)")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory") if k in r})


if __name__ == "__main__":
    main()

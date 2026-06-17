"""task374 u8 partial golf (was 5719). LOCKS: five3=Einsum(input) f32; five Conv-locked (vcnt=Conv);
vert/horiz Einsum-locked (csum/rsum=Einsum); L/maxL/minL chain f16. RECOVERS u8 (final assembly):
isMx/isMn BOOL decouple -> mxf/mnf=Cast(bool->u8); v0=Mul(fiveu,four) [fiveu=Cast(five->u8) split];
v1=Mul(mxf,three); v2=Mul(mnf,two); v3=Sub(v0,v1); Vout=Sub(v3,v2); Vp1=Add(Vout,one) -> drop Vu
cast, Pad reads Vp1. consts four/three/two/one u8-exclusive -> recolor; hf/big stay f16. output
stays BOOL (Pad->padded u8 -> Equal(padded,palp1) -> output). 265/265 expected.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8


def build():
    m = onnx.load("work/best/task374.onnx")
    g = m.graph
    new = []
    for nd in g.node:
        out = nd.output[0]
        if out in ("mxf", "mnf") and nd.op_type == "Cast":   # Cast(bool->f16) -> ->u8
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
            new.append(nd)
            continue
        if out == "v0":                 # Mul(five, four) -> Mul(fiveu, four); inject fiveu first
            new.append(helper.make_node("Cast", ["five"], ["fiveu"], to=U8))
            nd.input[:] = ["fiveu", "four"]
            new.append(nd)
            continue
        if out == "Vu" and nd.op_type == "Cast":             # Vp1 already u8 -> drop
            continue
        if nd.op_type == "Pad":         # Pad(Vu,...) -> Pad(Vp1,...)
            nd.input[:] = ["Vp1" if i == "Vu" else i for i in nd.input]
            new.append(nd)
            continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    keep = []
    for ini in g.initializer:
        nm = ini.name
        if nm in ("four", "three", "two", "one"):
            v = {"four": 4, "three": 3, "two": 2, "one": 1}[nm]
            keep.append(helper.make_tensor(nm, U8, list(ini.dims), [v] * int(np.prod(ini.dims) or 1)))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    u8set = {"mxf", "mnf", "v0", "v1", "v2", "v3", "Vout", "Vp1"}
    for vi in g.value_info:
        if vi.name in u8set:
            vi.type.tensor_type.elem_type = U8
    g.value_info.append(helper.make_tensor_value_info("fiveu", U8, [1, 1, 10, 10]))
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
    onnx.save(m, "/tmp/ng/task374_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task374_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task374.json"))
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

"""task245 u8 padded-only golf (was 5484). Shift chain locked; only the final pad-plane recovers.

Vp1=Einsum(input) f32 input-coupling; shifted=Einsum(trow,Scol) (NO u8 kernel); sm=Sub(shifted,M2f)
in[-1,1] NEGATIVE, sm2=Mul(sm,2) in[-2,2] NEGATIVE -> the whole shift-delta chain stays f16. But the
FINAL outp1=Add(Vp1h,sm2) in[0,4] is non-neg -> INSERT outp1u=Cast(outp1->u8), padded=Pad(outp1u)
[1,1,30,30] u8 (default pad const 0, same in u8), Equal(palp1[1..10] u8). Only padded 1800->900
recovers (everything else is tiny [1,1,10,10] coord/ArgMax planes). 266/266 byte-exact.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8


def build():
    m = onnx.load("work/best/task245.onnx")
    g = m.graph
    new_nodes = []
    for nd in g.node:
        out = nd.output[0]
        if out == "outp1":
            new_nodes.append(nd)
            new_nodes.append(helper.make_node("Cast", ["outp1"], ["outp1u"], to=U8))
            continue
        if out == "padded":           # Pad(outp1,...) -> Pad(outp1u,...)
            nd.input[:] = ["outp1u" if i == "outp1" else i for i in nd.input]
            new_nodes.append(nd)
            continue
        new_nodes.append(nd)
    g.ClearField("node")
    g.node.extend(new_nodes)

    keep = []
    for ini in g.initializer:
        if ini.name == "palp1":
            keep.append(helper.make_tensor("palp1", U8, [1, 10, 1, 1], list(range(1, 11))))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    for vi in g.value_info:
        if vi.name == "padded":
            vi.type.tensor_type.elem_type = U8
    g.value_info.append(helper.make_tensor_value_info("outp1u", U8, [1, 1, 10, 10]))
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
    onnx.save(m, "/tmp/ng/task245_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task245_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task245.json"))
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
    print(f"onnxruntime exact: {ev - bad}/{ev} evaluable ({len(exs)} total)")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory") if k in r})


if __name__ == "__main__":
    main()

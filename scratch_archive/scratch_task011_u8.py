"""task011 u8 final-tail golf (was 4292). Multi-Einsum core -> only the post-Einsum tail is u8.

V=Einsum(input,..) f32 input-coupling; block8/keyblock/out11 are also Einsum outputs (NO u8
kernel) so Vh/m8f/keyf/block8/keyblock/out11 are all f16-LOCKED. The ONLY u8-recoverable region is
the final assembly after out11: INSERT out11u=Cast(out11->u8) [out11 in 0..6], then
out11s=Add(out11u,sep5u8), Vp1=Add(out11s,one16u8), padded=Pad(Vp1)[1,1,30,30]. sep5/one16/palp1
-> u8. range_probe: out11s/Vp1/padded in 0..7. padded 1800->900 + out11s/Vp1 242->121. 265/265
byte-exact (Einsum math untouched, value-preserving).
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper as nh

U8 = TensorProto.UINT8


def build():
    m = onnx.load("work/best/task011.onnx")
    g = m.graph
    new_nodes = []
    for nd in g.node:
        out = nd.output[0]
        if out == "out11":
            new_nodes.append(nd)
            new_nodes.append(helper.make_node("Cast", ["out11"], ["out11u"], to=U8))
            continue
        if out == "out11s":          # Add(out11, sep5) -> Add(out11u, sep5)
            nd.input[:] = ["out11u", "sep5"]
            new_nodes.append(nd)
            continue
        new_nodes.append(nd)
    g.ClearField("node")
    g.node.extend(new_nodes)

    keep = []
    for ini in g.initializer:
        if ini.name == "sep5":
            arr = nh.to_array(ini).astype(np.uint8)
            keep.append(helper.make_tensor("sep5", U8, list(arr.shape), arr.flatten().tolist()))
        elif ini.name == "one16":
            keep.append(helper.make_tensor("one16", U8, list(ini.dims), [1]))
        elif ini.name == "palp1":
            keep.append(helper.make_tensor("palp1", U8, [1, 10, 1, 1], list(range(1, 11))))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    for vi in g.value_info:
        if vi.name in ("out11s", "Vp1", "padded"):
            vi.type.tensor_type.elem_type = U8
    g.value_info.append(helper.make_tensor_value_info("out11u", U8, [1, 1, 11, 11]))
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
    onnx.save(m, "/tmp/ng/task011_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task011_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task011.json"))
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

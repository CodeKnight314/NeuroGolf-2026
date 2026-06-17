"""task221 f32->f16 golf -- was 2830. t11=ReduceSum(input) (input-coupling, tiny 40B) -> t12=Slice ->
arithmetic t13=Sub(i4,t12)/t14=Mul(i5,t12)/t15=Add(t14,i6) -> Less masks (bool) -> Cast(f16) ->
Concat -> ConvTranspose. The big f32 is t15 [1,1,10,10] 400B. All probed int <=72 <=2048 -> f16-EXACT;
the Less comparisons on small ints are exact.

RECOVER: cast t11->t11_h f16 (input-coupling 40B stays f32, +20B; rewire t12 Slice <- t11_h); retype
consts i4/i5/i6 -> f16 (dual-use in both the f16 arithmetic AND the Less masks -> all-f16, no split).
F16_VI t12/t13/t14/t15. t26=Slice(input) + t27=Cast already f16-bound (ConvTranspose side untouched).
268/268 expected. Replica (dtype-only, byte-exact) -> hidden-set safe.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F16 = TensorProto.FLOAT16
RETYPE_INI = {"i4", "i5", "i6"}
F16_VI = {"t12", "t13", "t14", "t15"}


def build():
    m = onnx.load("work/best/task221.onnx")
    g = m.graph
    keep = []
    for ini in g.initializer:
        if ini.name in RETYPE_INI:
            keep.append(numpy_helper.from_array(numpy_helper.to_array(ini).astype(np.float16), ini.name))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)
    new = []
    for nd in g.node:
        out = nd.output[0]
        if out == "t12":                                # Slice(t11,..) -> Slice(t11_h,..)
            nd.input[:] = ["t11_h" if x == "t11" else x for x in nd.input]
        new.append(nd)
        if out == "t11":
            new.append(helper.make_node("Cast", ["t11"], ["t11_h"], to=F16))
    g.ClearField("node")
    g.node.extend(new)
    shp = {}
    for vi in g.value_info:
        shp[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if vi.name in F16_VI:
            vi.type.tensor_type.elem_type = F16
    g.value_info.append(helper.make_tensor_value_info("t11_h", F16, shp["t11"]))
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
    onnx.save(m, "/tmp/ng/task221_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task221_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task221.json"))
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

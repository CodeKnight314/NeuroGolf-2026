"""task128 f32->f16 golf -- was 6286. V=Einsum(input) value plane [1,1,15,15] (900B INPUT-COUPLING,
stays f32; only feeds Greater(V,half)->colored bool and ReduceMax(V)->vc). The recoverable 900B is
coloredf=Cast(colored bool->f32) -- NOT input-reading -> a pure cast flip, NO boundary cast needed.

coloredf is {0,1} -> ArgMax(coloredf) f16-exact (deterministic tie-break) and ReduceSum->hc f16.
RECOVER: flip casts coloredf/top to=1->10; retype iotaR->f16 (feeds ge/lt with top/lower); F16_VI
coloredf/hc/top/lower. half stays f32 (Greater(V f32,half)). vc f32 (ReduceMax of f32 V), vcf already
f16. All vals int <=14 <=2048 f16-exact. 268/268 expected. Replica (dtype-only) -> hidden-set safe.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

F16 = TensorProto.FLOAT16
RETYPE_INI = {"iotaR"}
CAST_FLIP = {"coloredf", "top"}                       # to=1 (f32) -> to=10 (f16)
F16_VI = {"coloredf", "hc", "top", "lower"}


def build():
    m = onnx.load("work/best/task128.onnx")
    g = m.graph
    keep = []
    for ini in g.initializer:
        if ini.name in RETYPE_INI:
            keep.append(numpy_helper.from_array(numpy_helper.to_array(ini).astype(np.float16), ini.name))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)
    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] in CAST_FLIP:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = F16
    for vi in g.value_info:
        if vi.name in F16_VI:
            vi.type.tensor_type.elem_type = F16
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
    onnx.save(m, "/tmp/ng/task128_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task128_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task128.json"))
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

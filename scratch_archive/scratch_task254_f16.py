"""task254 f32->f16 golf -- was 2737 (task10 family). V=Einsum(input) value plane -> u8 mask m5f
(==5); the count-rank chain ranks columns by height h, picking max/min. Value/output side already u8
(Vh/m5/maxcf/mincf/out1/out2/outV/Vp1/padded). The f32 mass is the rank chain: m5f32=Cast(m5f u8->
f32) (324B -- ReduceSum needs float, no u8 kernel) + h/hmax/zbig/hadj/nhadj/nmin/hmin (small, sentinel
1000). All probed int |v|<=1000<=2048 -> f16-EXACT; Equal(h,hmax)/Equal(hadj,hmin) are own-reduction
equalities (exact in any dtype); sentinel 1000 f16-exact.

RECOVER: flip casts m5f32/zcf to=1->10; retype consts zero32/big32->f16; F16_VI the rank chain.
V input-coupling stays f32 (Cast->u8 Vh). maxcf/mincf stay u8 (feed u8 Muls). 267/267 expected.
Replica (dtype-only, byte-exact) -> hidden-set safe.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

F16 = TensorProto.FLOAT16
RETYPE_INI = {"zero32", "big32"}
CAST_FLIP = {"m5f32", "zcf"}                       # to=1 (f32) -> to=10 (f16)
F16_VI = {"m5f32", "h", "hmax", "zcf", "zbig", "hadj", "nhadj", "nmin", "hmin"}


def build():
    m = onnx.load("work/best/task254.onnx")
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
    onnx.save(m, "/tmp/ng/task254_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task254_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task254.json"))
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

"""task239 f32->f16 golf -- was 7588. t15=ReduceSum(input) (input-coupling, stays f32) feeds reshapes
+ compares. The recoverable mass is three Cast(bool->f32) {0,1} MASK planes: t18=Cast(Greater) and
t21=Cast(And-of-Equal) (400B each [1,10,1,10]) + t35=Cast(Greater) (40B) -- the IDEAL f16 target
(flip the cast, zero boundary cost). Their ReduceSum count chains (t22/t23/t24/t39 and t36/t38) ->
f16; Equal(i9,t39)/GreaterOrEqual(i9,t38) stay bool with i9->f16.

RECOVER: flip casts t18/t21/t35 to=1->10; retype i9->f16; F16_VI the count chains. MatMul side
(t33/t46/t47) already f16. t15/t16/t25/t28/t30 input-coupling stay f32 (feed compares->bool). All
vals int <=24 <=2048 f16-exact; counts exact, ReduceSum has f16 kernel. 267/267 expected.
Replica (dtype-only, byte-exact) -> hidden-set safe.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

F16 = TensorProto.FLOAT16
RETYPE_INI = {"i9"}
CAST_FLIP = {"t18", "t21", "t35"}                 # Cast(bool->f32) -> Cast(bool->f16)
F16_VI = {"t18", "t21", "t22", "t23", "t24", "t35", "t36", "t38", "t39"}


def build():
    m = onnx.load("work/best/task239.onnx")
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
    onnx.save(m, "/tmp/ng/task239_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task239_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task239.json"))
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

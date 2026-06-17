"""task247 f32->f16 golf -- was 2182. Row/col reductions -> a MatMul score t5 -> Slice -> Less/Equal
masks -> Pad. All probed values f16-exact: t5<=447, t10/t16<=75, t9/t11<=9, t21<=3 (all <=2048).
Less(t16,t10) and Equal(t9,ReduceMax(t9)) are exact on these integers in f16.

LOCK: t1=ReduceSum(input) input-coupling f32. RECOVER f16: cast t1->t1_h once; t3=ReduceSum(t1_h),
t5=MatMul(t1_h,i4_h) and the downstream t9/t10/t11/t16/t21 retype f16; consts i4/i22/i25 -> f16.
The Equal/Less/And outputs stay bool. 268/268 expected. Replica (dtype-only) -> hidden-set safe.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F16 = TensorProto.FLOAT16
RETYPE_INI = {"i4", "i22", "i25"}                 # MatMul wt + the two compare consts
REWIRE = {"t3", "t5"}                             # nodes whose t1 operand -> t1_h
CAST_FLIP = {"t19"}                               # Cast(bool->f32) -> bool->f16 (feeds ReduceSum t21)
F16_VI = {"t1_h", "t3", "t5", "t9", "t10", "t11", "t16", "t19", "t21"}


def build():
    m = onnx.load("work/best/task247.onnx")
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
        if out in REWIRE:
            nd.input[:] = ["t1_h" if x == "t1" else x for x in nd.input]
        if nd.op_type == "Cast" and out in CAST_FLIP:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = F16
        new.append(nd)
        if out == "t1":
            new.append(helper.make_node("Cast", ["t1"], ["t1_h"], to=F16))
    g.ClearField("node")
    g.node.extend(new)
    for vi in g.value_info:
        if vi.name in F16_VI:
            vi.type.tensor_type.elem_type = F16
    # t1_h shape == t1 shape
    t1shape = next(list(d.dim_value for d in v.type.tensor_type.shape.dim)
                   for v in g.value_info if v.name == "t1")
    g.value_info.append(helper.make_tensor_value_info("t1_h", F16, t1shape))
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
    onnx.save(m, "/tmp/ng/task247_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task247_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task247.json"))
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

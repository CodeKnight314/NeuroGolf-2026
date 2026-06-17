"""task288 f32->f16 golf -- was 3609. Two interleaved chains:
 (A) COLOR path: t14=ReduceSum(input) count -> +1000*absent -> +palette -> ReduceMin -> Equal -> t23
     (1,10,1,1) color value, fed into the FINAL Where(t59, t23, input)->output. Because the output
     Where's other branch is `input` (f32, contract-fixed, FREE but uncastable), t23 MUST stay f32 to
     match -> the whole color chain (t14/t16/t17/t18/t19/t20/t21/t23) is f32-LOCKED by output coupling.
 (B) SPATIAL/mask/coord path: t26=Slice(input), masks (t37/t41 {0,1}), value t38/t39/t42, ArgMax
     coords t35/t44/t45 -> t46..t51 -> bool t52..t58 -> Pad t59. All probed int, |v|<=1069<=2048 ->
     f16-EXACT; ArgMax inputs t33/t43 are EXACT {0,1}/small-int so tie-break is identical in f16.

RECOVER (B) to f16: insert t24_h=Cast(t24->f16) [t24=ReduceMax(input) input-coupling, 120B stays f32]
and t26_h=Cast(t26->f16) [t26=Slice(input) input-coupling, 324B stays f32]; rewire t25<-t24_h,
t31/t38<-t26_h. Retype consts i8,i9 -> f16; SPLIT i2 (f32 for color t17; new i2_h f16 for t33/t38).
Flip casts t35/t37/t41/t46/t47 to=1->10 (NOT t16/t23 -- color path). 266/266 expected.
Replica (dtype/split-only, byte-exact) -> hidden-set safe.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F16 = TensorProto.FLOAT16
RETYPE_INI = {"i8", "i9"}                                  # compare consts -> f16
CAST_FLIP = {"t35", "t37", "t41", "t46", "t47"}           # to=1 (f32) -> to=10 (f16)
# count-diff branch (t29/t31/t32/t33) stays f32: t28 is input-coupling and the branch is
# all-36B, casting t28 would net-lose; t31 reads the ORIGINAL f32 t26 (not t26_h).
F16_VI = {"t25", "t35", "t37", "t38", "t39", "t41",
          "t42", "t43", "t46", "t47", "t48", "t49", "t50", "t51"}


def build():
    m = onnx.load("work/best/task288.onnx")
    g = m.graph
    # --- initializers: retype i8/i9 f16; split i2 (keep f32) + add i2_h f16 ---
    i2dims = None
    keep = []
    for ini in g.initializer:
        if ini.name in RETYPE_INI:
            keep.append(numpy_helper.from_array(numpy_helper.to_array(ini).astype(np.float16), ini.name))
        else:
            keep.append(ini)
        if ini.name == "i2":
            i2dims = list(ini.dims)
            i2val = numpy_helper.to_array(ini).astype(np.float16)
    keep.append(numpy_helper.from_array(i2val, "i2_h"))
    g.ClearField("initializer")
    g.initializer.extend(keep)

    # --- nodes: rewire input-coupling, flip casts, insert boundary casts ---
    new = []
    for nd in g.node:
        out = nd.output[0]
        if out == "t25":                                   # ReduceSum(t24,..) -> t24_h
            nd.input[:] = ["t24_h" if x == "t24" else x for x in nd.input]
        if out == "t38":                                   # Sub(i2,t26) -> Sub(i2_h,t26_h)
            nd.input[:] = [{"i2": "i2_h", "t26": "t26_h"}.get(x, x) for x in nd.input]
        if nd.op_type == "Cast" and out in CAST_FLIP:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = F16
        new.append(nd)
        if out == "t24":
            new.append(helper.make_node("Cast", ["t24"], ["t24_h"], to=F16))
        if out == "t26":
            new.append(helper.make_node("Cast", ["t26"], ["t26_h"], to=F16))
    g.ClearField("node")
    g.node.extend(new)

    # --- value_info dtypes ---
    shp = {}
    for vi in g.value_info:
        shp[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if vi.name in F16_VI:
            vi.type.tensor_type.elem_type = F16
    g.value_info.append(helper.make_tensor_value_info("t24_h", F16, shp["t24"]))
    g.value_info.append(helper.make_tensor_value_info("t26_h", F16, shp["t26"]))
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
    onnx.save(m, "/tmp/ng/task288_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task288_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task288.json"))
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

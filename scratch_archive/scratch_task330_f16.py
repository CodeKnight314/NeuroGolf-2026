"""task330 f32->f16 golf -- was 7841 (opset17/ir8). 8-conn flood label (already f16: nlabels/pooled
chain) -> per-label count via ScatterND-add + Gather -> ==6 split into 2 color channels -> u8 value
plane -> Pad(sent99) -> Equal(palette). The remaining f32 mass is the value/count chain:
mask10=Slice(input) (400B, INPUT-COUPLING), hist=ScatterND-add (404B), count=Gather(hist) (400B),
ch2_10/ch1_10=Where (400B each), m2=Mul (400B), vp10f=Add (400B). All probed int <=8 -> f16-EXACT.
No MatMul/Conv/Einsum/ReduceSum locks (MaxPool/ScatterND/Gather/Where all have f16 kernels).

RECOVER: insert mask10_h=Cast(mask10->f16) (mask10 input-coupling stays f32 400B; rewire its 4
consumers Greater/ScatterND-updates/2x Where -> mask10_h). Retype hist/count/ch2_10/ch1_10/m2/vp10f
+ consts HIST_INIT/ZERO/SIX/TWO_F -> f16. vp10=Cast(vp10f->u8) unchanged (f16->u8). 267/267 expected.
Replica (dtype-only, byte-exact) -> hidden-set safe.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F16 = TensorProto.FLOAT16
# ScatterND reduction=add has NO f16 kernel (ORT) -> hist/count/eq6 SPINE stays f32. eq6 is the
# Where CONDITION (bool) regardless of count dtype, so the value chain still f16's via mask10_h.
RETYPE_INI = {"ZERO", "TWO_F"}                               # NOT HIST_INIT (ScatterND), NOT SIX (vs f32 count)
MASK_CONSUMERS = {"mask_bool", "ch2_10", "ch1_10"}           # rewire mask10 -> mask10_h (NOT ScatterND hist)
F16_VI = {"ch2_10", "ch1_10", "m2", "vp10f"}


def build():
    m = onnx.load("work/best/task330.onnx")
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
        if out in MASK_CONSUMERS:
            nd.input[:] = ["mask10_h" if x == "mask10" else x for x in nd.input]
        new.append(nd)
        if out == "mask10":
            new.append(helper.make_node("Cast", ["mask10"], ["mask10_h"], to=F16))
    g.ClearField("node")
    g.node.extend(new)

    shp = {}
    for vi in g.value_info:
        shp[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if vi.name in F16_VI:
            vi.type.tensor_type.elem_type = F16
    g.value_info.append(helper.make_tensor_value_info("mask10_h", F16, shp["mask10"]))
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
    onnx.save(m, "/tmp/ng/task330_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task330_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task330.json"))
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

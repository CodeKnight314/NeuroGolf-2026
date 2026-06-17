"""task304 f32->f16 golf -- was 2093. Most-common-color cell pattern -> 3x3 mask outer-product ->
9x9 expand -> u8 tail -> Pad -> Equal(palette).

Tail already u8 (out9h/Vp1/padded). The big f32 mass is out6=Einsum(mask3,V3) outer-product (324B)
and out9=Reshape(out6) (324B), both <=9 int -> f16. The Einsum LOCK is only on the SMALL (36B)
mask3/V3 = Einsum(input,..) input-coupling; cast THOSE (cheap) so out6=Einsum(mask3_h,V3_h)->f16.
Index chain (count/cadj/maxc/ind, cadj has a -1000 sentinel) stays f32 -- untouched, off value path.
out9h=Cast(out9_f16->u8) unchanged. 268/268 expected. Replica (dtype-only) -> hidden-set safe.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

F16 = TensorProto.FLOAT16
F16_VI = {"mask3_h", "V3_h", "out6", "out9"}


def build():
    m = onnx.load("work/best/task304.onnx")
    g = m.graph
    new = []
    for nd in g.node:
        out = nd.output[0]
        if out == "out6":                       # Einsum(mask3,V3) -> Einsum(mask3_h,V3_h)
            nd.input[:] = [{"mask3": "mask3_h", "V3": "V3_h"}.get(x, x) for x in nd.input]
        new.append(nd)
        if out == "mask3":
            new.append(helper.make_node("Cast", ["mask3"], ["mask3_h"], to=F16))
        if out == "V3":
            new.append(helper.make_node("Cast", ["V3"], ["V3_h"], to=F16))
    g.ClearField("node")
    g.node.extend(new)
    for vi in g.value_info:
        if vi.name in F16_VI:
            vi.type.tensor_type.elem_type = F16
    g.value_info.append(helper.make_tensor_value_info("mask3_h", F16, [1, 1, 3, 3]))
    g.value_info.append(helper.make_tensor_value_info("V3_h", F16, [1, 1, 3, 3]))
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
    onnx.save(m, "/tmp/ng/task304_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task304_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task304.json"))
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

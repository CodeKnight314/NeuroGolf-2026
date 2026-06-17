"""task78 u8 VALUE-TAIL golf (was 4140).

Einsum-cored (Ve=Einsum(input,...) f32, input-coupling, stays f32; Vef=Cast->f16 entry). The value
plane to output is a clean 3-tensor tail: two_or_0=Where(new2,c2,c0) in {0,2}; outV=Where(ones,c1,
two_or_0) in {0,1,2}; outV4=Reshape(outV); oh=Equal(outV4,pal) bool; output=Pad(oh). All value
tensors int in [0,2] -> u8-safe. The NEGATIVE rank chain (rank -4..10, low1 -1..4) feeds only BOOL
masks (ge1/len2/new2 via GE/LE) -> NOT on the value path -> leave it f16 (no RAMP-SHIFT needed).
ReduceMax/ReduceSum/Einsum all on the mask/index side.

Retype two_or_0/outV/outV4 -> u8; SPLIT dual-use consts c1 (Equal(V,c1) f16 + Where outV u8) and c2
(Equal(V,c2) f16 + Where two_or_0 u8) by adding c1_u8/c2_u8; c0 -> c0_u8 (single-use); pal -> pal_u8.
Where(bool,u8,u8)->u8 OK; Equal(u8,u8)->bool OK; bool-Pad OK (opset14). Save 300B (4140->3840,
+~0.075). Morphology byte-identical; hidden-safe (dtype-only replica).
"""
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

U8 = TensorProto.UINT8
TAIL_U8 = ["two_or_0", "outV", "outV4"]


def build():
    m = onnx.load("work/best/task078.onnx")
    g = m.graph

    # read const values, assert int + u8-safe, add u8 copies
    by = {it.name: numpy_helper.to_array(it) for it in g.initializer}
    for nm in ("c0", "c1", "c2", "pal"):
        a = by[nm]
        assert np.all(a == np.round(a)) and a.min() >= 0 and a.max() <= 255, (nm, a.min(), a.max())
    g.initializer.append(numpy_helper.from_array(by["c0"].astype(np.uint8), "c0_u8"))
    g.initializer.append(numpy_helper.from_array(by["c1"].astype(np.uint8), "c1_u8"))
    g.initializer.append(numpy_helper.from_array(by["c2"].astype(np.uint8), "c2_u8"))
    g.initializer.append(numpy_helper.from_array(by["pal"].astype(np.uint8), "pal_u8"))

    # rewire the value tail
    def rewire(out_name, new_inputs):
        nd = next(n for n in g.node if n.output[0] == out_name)
        assert len(new_inputs) == len(nd.input), (out_name, list(nd.input))
        for i, x in enumerate(new_inputs):
            nd.input[i] = x
    rewire("two_or_0", ["new2", "c2_u8", "c0_u8"])
    rewire("outV", ["ones", "c1_u8", "two_or_0"])
    rewire("oh", ["outV4", "pal_u8"])

    # drop now-unused inits (c0/pal single-use; c1/c2 still used by the f16 Equals)
    used = set()
    for nd in g.node:
        used.update(nd.input)
    keep = [it for it in g.initializer if it.name in used]
    g.ClearField("initializer")
    g.initializer.extend(keep)

    # retype value-tail value_info -> u8
    for vi in g.value_info:
        if vi.name in TAIL_U8:
            vi.type.tensor_type.elem_type = U8
    return m


def onehot(grid):
    a = np.asarray(grid); H, W = a.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(min(H, 30)):
        for c in range(min(W, 30)):
            x[0, a[r, c], r, c] = 1.0
    return x


def main():
    m = build()
    onnx.checker.check_model(m)
    os.makedirs("/tmp/ng", exist_ok=True)
    out = "/tmp/ng/task78_u8tail.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task078.json"))
    exs = t["train"] + t["test"] + t.get("arc-gen", [])
    bad = ev = 0
    for k, ex in enumerate(exs):
        gi = np.asarray(ex["input"]); go = np.asarray(ex["output"])
        if max(gi.shape) > 30 or max(go.shape) > 30:
            continue
        ev += 1
        y = sess.run(None, {"input": onehot(gi)})[0]
        if not np.array_equal(y > 0, onehot(go) > 0):
            bad += 1
            if bad <= 3:
                print("MISMATCH ex", k, gi.shape, "->", go.shape)
    print(f"onnxruntime exact: {ev - bad}/{ev} ({len(exs)} total)")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory") if k in r})


if __name__ == "__main__":
    main()

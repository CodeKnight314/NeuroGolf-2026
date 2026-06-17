"""task341 u8 MASK-CHAIN golf (was 4035).

10x10 dilation+recolor net. Output is Where(t25_bool, i8_color, input) — assembled directly (no
value plane). The MASK chain t10..t18 ({0,1} dilations + a [0,3] combine) is u8-able, EXCEPT the
two Conv inputs t17/t19 (Conv has NO u8 kernel) which need an f16 boundary cast. Convs t20/t22 and
their Greater(.,2.5) stay f16.

range_probe: all mask tensors {0,1}, t20/t22 in [0,3] -> u8-safe where convertible. Convert
t10,t11,t12,t13,t14,t15,t16,t18 + t17,t19 (Mul outputs) -> u8; i3 (Sub const, =1) -> u8; flip
Cast(t9->t10) to UINT8; INSERT t17f=Cast(t17->f16), t19f=Cast(t19->f16) and rewire the two Convs.
u8 Sub/Mul/MaxPool (opset14 OK). Net -600B (8 masks save 800B, t17/t19 boundary +400B f16 casts
minus 200B from t17/t19 going u8). 4035->3435 (+~0.16). Morphology byte-identical; hidden-safe.
"""
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

U8 = TensorProto.UINT8
F16 = TensorProto.FLOAT16
VAL_U8 = ["t10", "t11", "t12", "t13", "t14", "t15", "t16", "t17", "t18", "t19"]


def build():
    m = onnx.load("work/best/task341.onnx")
    g = m.graph
    assert any(o.domain in ("", "ai.onnx") and o.version >= 14 for o in m.opset_import), "need opset>=14"

    # i3 (Sub const) -> u8 (must be small non-neg int, =1)
    new_inits = []
    for it in g.initializer:
        if it.name == "i3":
            a = numpy_helper.to_array(it)
            assert np.all(a == np.round(a)) and a.min() >= 0 and a.max() <= 255, (a.min(), a.max())
            new_inits.append(numpy_helper.from_array(a.astype(np.uint8), "i3"))
        else:
            new_inits.append(it)
    g.ClearField("initializer")
    g.initializer.extend(new_inits)

    new = []
    for nd in g.node:
        out = nd.output[0]
        if nd.op_type == "Cast" and out == "t10":
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
            new.append(nd)
        elif nd.op_type == "Mul" and out == "t17":
            new.append(nd)
            new.append(helper.make_node("Cast", ["t17"], ["t17f"], to=F16))
        elif nd.op_type == "Mul" and out == "t19":
            new.append(nd)
            new.append(helper.make_node("Cast", ["t19"], ["t19f"], to=F16))
        elif nd.op_type == "Conv" and out == "t20":
            nd.input[0] = "t17f"
            new.append(nd)
        elif nd.op_type == "Conv" and out == "t22":
            nd.input[0] = "t19f"
            new.append(nd)
        else:
            new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    have = {vi.name for vi in g.value_info}
    for vi in g.value_info:
        if vi.name in VAL_U8:
            vi.type.tensor_type.elem_type = U8
    # add boundary f16 casts (same shape as t17/t19 = [1,1,10,10])
    shp = [1, 1, 10, 10]
    for nm in ("t17f", "t19f"):
        if nm not in have:
            g.value_info.append(helper.make_tensor_value_info(nm, F16, shp))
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
    out = "/tmp/ng/task341_u8value.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task341.json"))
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

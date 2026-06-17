"""task139 u8 VALUE-CHAIN golf (was 2299).

Small 9x9 cross-dilation + recolor net. t9=Slice(input) f32 (input-coupling, stays f32);
everything after is {0,1} masks or small-int color planes -> fully u8-able post-Slice:
  t10=Cast(t9->u8) {0,1}; t11/t12=MaxPool(t10) (u8 MaxPool OK); t13=Mul(t11,t12) (u8 Mul opset14);
  t14=Greater(t13,0) / t15=Greater(t10,0) bool [i3 0.5->u8 0, since Greater(int,0)==Greater(int,0.5)
  on {0,1}]; t16=Where(t14,7,0) u8; t17=Where(t15,4,t16) u8; t18=Equal(t17,pal) bool; Pad(t18).

range_probe: t16/t17 in [0,7], masks in {0,1} -> all u8-safe. Convert the 6 f16 tensors
(t10,t11,t12,t13,t16,t17 @162B) -> u8 (486B saved). 2299->1813 (+~0.237). The scanner under-counted
(+0.07) because it traced only the value path (t16/t17), missing the u8-able MASKS (t10-t13).
Morphology byte-identical; hidden-safe (dtype-only replica).
"""
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

U8 = TensorProto.UINT8
VAL_U8 = ["t10", "t11", "t12", "t13", "t16", "t17"]
# consts -> u8: i3 threshold 0.5 -> 0 (>0.5==>0 on ints); i4/i5/i6 color vals; i8 palette
CONSTS_U8 = {"i3": 0, "i4": None, "i5": None, "i6": None, "i8": None}


def build():
    m = onnx.load("work/best/task139.onnx")
    g = m.graph
    # u8 Mul/Add/Sub need opset>=14
    op = next(o for o in m.opset_import if o.domain in ("", "ai.onnx"))
    if op.version < 14:
        op.version = 14

    new_inits = []
    for it in g.initializer:
        if it.name in CONSTS_U8:
            forced = CONSTS_U8[it.name]
            if forced is not None:
                arr = np.array(forced, np.uint8)
            else:
                a = numpy_helper.to_array(it)
                assert np.all(a == np.round(a)) and a.min() >= 0 and a.max() <= 255, (it.name, a.min(), a.max())
                arr = a.astype(np.uint8)
            new_inits.append(numpy_helper.from_array(arr, it.name))
        else:
            new_inits.append(it)
    g.ClearField("initializer")
    g.initializer.extend(new_inits)

    # flip Cast(t9 -> t10) to=UINT8
    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] == "t10":
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8

    # retype value-chain value_info -> u8
    for vi in g.value_info:
        if vi.name in VAL_U8:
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
    out = "/tmp/ng/task139_u8value.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task139.json"))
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

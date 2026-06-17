"""task192 u8 recolor-TAIL golf (was 16850).

The net is a pattern-detect + recolor net that reads the FREE f32 `input` directly
(ReduceSum(input)->t14 in-grid mask, Conv(input)->t16 2x2 feature, ReduceSum(input)->t21
channel counts). Those f32 planes (t14 3600B, t16 3364B) are INPUT-COUPLING — cropping or
casting them forces a [1,10,S,S] 10-channel plane that dwarfs any saving, so they stay f32.
ConvTranspose t19 stays f16 (no u8 kernel).

The SAFE win is the recolor TAIL: t24/t25/t26/t27 hold only small color ints (range_probe:
t26/t27 in [0,99], t25 1..9, t24 0..8 — all int, u8-safe). The out-of-grid sentinel is
already 99 (non-negative -> NO flip needed; Equal(99,palette 0..9)=all-false=out-of-grid
all-zero, byte-identical). Retype the tail f16->u8:
  t24=Cast(t23 i64 -> UINT8); t25=Add(t24,i11) u8 (opset14 OK); t26=Where(t15,i12,i13) u8;
  t27=Where(t20,t25,t26) u8; output=Equal(t27,i2_u8).
Drops t26 (1800->900) + t27 (1800->900) = -1800B. 16850 -> ~15050 (+~0.11). Morphology
byte-identical (only tail dtype changes). Hidden-safe: function-preserving replica.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


U8 = TensorProto.UINT8
# tail consts to retype f16 -> u8 (all single-use, small ints / sentinel 99)
CONSTS_U8 = {"i2", "i11", "i12", "i13"}
# tail intermediates to retype -> u8
TAIL_U8 = {"t24", "t25", "t26", "t27"}


def build():
    m = onnx.load("work/best/task192.onnx")
    g = m.graph
    assert any(op.domain in ("", "ai.onnx") and op.version >= 14 for op in m.opset_import), \
        "need opset>=14 for u8 Add"

    # retype tail initializers f16 -> u8 (exact: all values are small non-neg ints incl 99)
    new_inits = []
    for it in g.initializer:
        if it.name in CONSTS_U8:
            arr = numpy_helper.to_array(it)
            assert np.all(arr == np.round(arr)) and arr.min() >= 0 and arr.max() <= 255, \
                (it.name, arr.min(), arr.max())
            new_inits.append(numpy_helper.from_array(arr.astype(np.uint8), it.name))
        else:
            new_inits.append(it)
    g.ClearField("initializer")
    g.initializer.extend(new_inits)

    # flip Cast(t23 -> t24) to=UINT8
    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] == "t24":
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8

    # retype tail value_info -> u8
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
    out = "/tmp/ng/task192_u8tail.onnx"
    import os
    os.makedirs("/tmp/ng", exist_ok=True)
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task192.json"))
    exs = t["train"] + t["test"] + t.get("arc-gen", [])
    bad = ev = 0
    for k, ex in enumerate(exs):
        gi = np.asarray(ex["input"]); go = np.asarray(ex["output"])
        if max(go.shape) > 30 or max(gi.shape) > 30:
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

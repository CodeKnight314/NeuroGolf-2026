"""task33 u8 value-chain golf (was 11427).

Whole net after the input-coupling Einsum is a value plane (colours 1..10) + {0,1} marker
masks, built ONLY by Cast/Reshape/Gather/Where/ReduceMax/Expand/Greater/Pad/Equal -- every op
u8-OK @opset14, NO arithmetic. Range-probe: every f16 tensor is a non-neg int in [0,10].

LOCKED f32: Ve = Einsum(input,wv,Esel,Esel) (input-coupling). Cast(Ve f32 -> u8) is exact
(value 1..10). Cast(MARKp bool -> u8). Consts: pal/c1 -> u8.
THRESHOLD COLLAPSE x2 (>thr on integers): oh=1.5 -> u8 1 (Vp>1.5 == Vp>1 for ints);
half=0.5 -> u8 0 (TILEf in {0,1}, >0.5 == >0). Both byte-identical.
Keep bool: MARKp/TILEp/sepm (conditions). Pure dtype golf -> hidden-correct. est ~6954 (+0.50).
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8
CASTS_TO_U8 = {"Vef", "MARKpf"}
U8_TENSORS = {"Vef", "V", "Vr5", "Sv", "Vpr", "Vp", "MARKpf", "B", "Tmax", "Tex",
              "TILEf", "inner", "pout", "g1", "g2", "final17", "f4", "f30"}


def build():
    m = onnx.load("work/best/task033.onnx")
    g = m.graph

    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] in CASTS_TO_U8:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8

    keep = []
    for ini in g.initializer:
        if ini.name == "pal":
            keep.append(helper.make_tensor("pal", U8, [1, 10, 1, 1], list(range(1, 11))))
        elif ini.name == "c1":
            keep.append(helper.make_tensor("c1", U8, [], [1]))
        elif ini.name == "oh":
            keep.append(helper.make_tensor("oh", U8, [], [1]))     # Vp>1.5 == Vp>1
        elif ini.name == "half":
            keep.append(helper.make_tensor("half", U8, [], [0]))   # TILEf>0.5 == TILEf>0
        else:
            keep.append(ini)  # wv/Esel stay f32; indices/shapes i64; sepm bool
    g.ClearField("initializer")
    g.initializer.extend(keep)

    for vi in g.value_info:
        if vi.name in U8_TENSORS:
            vi.type.tensor_type.elem_type = U8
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
    onnx.save(m, "/tmp/ng/task033_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task033_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task033.json"))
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

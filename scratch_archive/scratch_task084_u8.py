"""task84 u8 value-chain golf (was 7247).

The dominant mass is a VALUE-PLANE chain t28->t29->t30 (Where) -> t37->t38 (Add) ->
t39 (Pad) -> Equal(palette) = 5x[1,1,21,21] @882 f16 + [1,1,30,30] @1800 f16. Probe over
all examples: every one is a non-negative integer in [0,200] (colours {0..9}, marker offsets
{100,200}, pad sentinel 100) -> u8-safe. Built ONLY by Where/Add/Pad/Equal (all u8-OK @14).

The upstream coordinate cluster (t22/t23/t24 + ramps i6/i7/i8) stays f16: t24=Sub(t23,i6)
goes NEGATIVE (min -18). It bridges to the value plane ONLY through bool Equal/GreaterOrEqual
outputs (t25/t26/t27/t31/t34) -> dtype-free bridge, no cast needed. The f32 scalar reductions
(t16/t17/t18 ReduceSum, t20/t21 ReduceMax) are input-coupling-locked; t19=Cast(t18 f32->u8)
is exact (value 1..9).

SUB-LEVER (split dual-role const): i11=0 is used BOTH as an f16 Equal operand (Equal(i7,i11)
-> t27, needs f16 to match ramp i7) AND a u8 Where branch (Where(t25,i9,i11) -> t28). Split:
add i11u8 (u8) for the Where, keep i11 f16 for the Equal.

u8 cluster: t19,t28,t29,t30,t32,t33,t35,t36,t37,t38,t39. Casts t18->t19, t31->t32, t34->t35
flip to UINT8. Consts i9,i10,i12,i14(pad),i15(palette) -> u8; i11 split. Byte-exact dtype-only
golf => hidden-correct. Savings ~3189B -> est ~4058 (+0.58).
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8
CASTS_TO_U8 = {"t19", "t32", "t35"}
U8_TENSORS = {"t19", "t28", "t29", "t30", "t32", "t33", "t35", "t36", "t37", "t38", "t39"}


def build():
    m = onnx.load("work/best/task084.onnx")
    g = m.graph

    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] in CASTS_TO_U8:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
        # reroute the u8 Where branch to the split u8 copy of i11
        if nd.output[0] == "t28":
            nd.input[:] = ["i11u8" if i == "i11" else i for i in nd.input]

    keep = []
    for ini in g.initializer:
        if ini.name == "i9":
            keep.append(helper.make_tensor("i9", U8, [1], [2]))
        elif ini.name == "i10":
            keep.append(helper.make_tensor("i10", U8, [1], [4]))
        elif ini.name == "i12":
            keep.append(helper.make_tensor("i12", U8, [1], [100]))
        elif ini.name == "i14":
            keep.append(helper.make_tensor("i14", U8, [], [100]))
        elif ini.name == "i15":
            keep.append(helper.make_tensor("i15", U8, [1, 10, 1, 1], list(range(10))))
        else:
            keep.append(ini)  # i6/i7/i8/i11 stay f16
    keep.append(helper.make_tensor("i11u8", U8, [1], [0]))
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
    onnx.save(m, "/tmp/ng/task084_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task084_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task084.json"))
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

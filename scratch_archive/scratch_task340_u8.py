"""task340 u8 value+mask chain golf (was 18263). Symmetry/reflection value-plane net.

Almost the entire net is value-plane (t16 = Einsum value plane -> Gather reflections t33..t40 ->
Where-overlay t48/t61/t68/t75/t82 -> Pad t83 -> Equal(palette)) + {0,1} presence masks
(Cast(bool)->ReduceMax->Greater). All integer (colours 1..10, masks {0,1}); built by
Gather/Where/Equal/ReduceMax/Pad — every one u8-OK. f16->u8 halves the whole chain.

LOCKED f32: t15 = Einsum(input,...) (input-coupling). KEPT f16: the index/coordinate chain
(t20/t21/t24/t28/t29/t32/t49/t50) — ArgMax/Less coordinate math, small; ArgMax kept off u8.
SPLIT const: i6=1.0 is BOTH a value (Where t48 -> i6u8=1 u8) and a coordinate const
(Sub/Equal/GE vs ramps i12/i13 -> keep i6 f16). i5=0.5 threshold -> u8 0 (>0.5 == >0 for
non-negative integers t17/t58 etc). palette i3 -> u8 [1..10]. Pad default 0 dodges palette.
Tries DIRECT t16 = Cast(t15 f32 -> u8); verifier confirms exactness (Einsum on one-hot gives
exact integers). Byte-exact dtype-only golf => hidden-correct.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8

U8_TENSORS = {"t16", "t17", "t18", "t25", "t26", "t33", "t34", "t35", "t36", "t37", "t38",
              "t40", "t48", "t57", "t58", "t61", "t64", "t65", "t68", "t71", "t72", "t75",
              "t78", "t79", "t82", "t83"}
CASTS_TO_U8 = {"t16", "t57", "t64", "t71", "t78"}  # Cast 'to' attr -> u8 (rest of casts stay f16)


def build():
    m = onnx.load("work/best/task340.onnx")
    g = m.graph

    # Cast 'to' -> u8 on the value/mask-originating casts
    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] in CASTS_TO_U8:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
        # reroute the value Where t48 to the u8 background const
        if nd.output[0] == "t48":
            nd.input[:] = ["i6u8" if i == "i6" else i for i in nd.input]

    # consts: palette i3 -> u8 [1..10]; threshold i5 -> u8 0; add i6u8 = u8 1
    keep = []
    for ini in g.initializer:
        if ini.name == "i3":
            keep.append(helper.make_tensor("i3", U8, [1, 10, 1, 1], list(range(1, 11))))
        elif ini.name == "i5":
            keep.append(helper.make_tensor("i5", U8, [], [0]))
        else:
            keep.append(ini)
    keep.append(helper.make_tensor("i6u8", U8, [], [1]))
    g.ClearField("initializer")
    g.initializer.extend(keep)

    # retype value_info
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
    onnx.save(m, "/tmp/ng/task340_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task340_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task340.json"))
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

"""task47 f32->f16 golf -- was 2182. Two strided Convs read row/col structure; Slices + Greater/
Mul/Sub build small coordinate tensors; MatMul(t22,t25)->t26 then Equal(t26,i27)->Pad.

t26=MatMul maxes at 3 (range-probed), all values <=3 integer -> Equal(t26,i27) is f16-EXACT and the
whole post-Slice chain is f16-safe. LOCKS (stay f32): Conv weights i5/i13 (Conv operand must match
the f32 input); t6/t14 = Conv(input) outputs input-coupling. Cheapest boundary: cast the small
Slices t8/t16 (36B) NOT the Conv outputs (120B). RECOVERS f16: t8_h/t16_h + t10/t11/t12/t18/t19/t20/
t22/t23/t24/t25/t26 and consts i0/i1/i2/i21/i27. Flip t10/t18 Cast to=1->10. 268/268 expected.
Replica (dtype-only) -> hidden-set safe.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F16 = TensorProto.FLOAT16
RETYPE_INI = {"i0", "i1", "i2", "i21", "i27"}        # f32 consts on the f16 chain (NOT i5/i13 conv wts)
CAST_FLIP = {"t10", "t18"}                            # Cast bool->f32 -> bool->f16
REWIRE = {"t9", "t12", "t17", "t20", "t25"}          # nodes whose t8/t16 operand becomes f16
F16_VI = {"t8_h", "t16_h", "t10", "t11", "t12", "t18", "t19", "t20",
          "t22", "t23", "t24", "t25", "t26"}


def build():
    m = onnx.load("work/best/task047.onnx")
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
        if nd.op_type == "Cast" and out in CAST_FLIP:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = F16
        if out in REWIRE:
            nd.input[:] = [{"t8": "t8_h", "t16": "t16_h"}.get(x, x) for x in nd.input]
        new.append(nd)
        if out == "t8":
            new.append(helper.make_node("Cast", ["t8"], ["t8_h"], to=F16))
        if out == "t16":
            new.append(helper.make_node("Cast", ["t16"], ["t16_h"], to=F16))
    g.ClearField("node")
    g.node.extend(new)

    for vi in g.value_info:
        if vi.name in F16_VI:
            vi.type.tensor_type.elem_type = F16
    g.value_info.append(helper.make_tensor_value_info("t8_h", F16, [1, 1, 9, 1]))
    g.value_info.append(helper.make_tensor_value_info("t16_h", F16, [1, 1, 1, 9]))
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
    onnx.save(m, "/tmp/ng/task47_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task47_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task047.json"))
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

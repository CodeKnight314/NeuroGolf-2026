"""task183 u8 value-chain golf — was 6050. Quadrant corner recolor (square 6/8/10): corners hold 4
colors, inner 8-pattern takes its quadrant corner's color. Output one-hot, thresholded >0.

LOCKS (stay f32): t33/t34 (1,10,30,1) MatMul corner-read operands 1200B each; the index chain
t24/t27/t28/t43/t44 (ReduceSum/Sub/Mul) + bool masks t45/t46/t51/t52/t53 — ALL off the value path.
RECOVERS u8 (value path, all one-hot {0,1}): the four corner Casts t39/t40/t41/t42 already form a
dtype boundary (Cast to=10 f16) downstream of the f32 MatMuls -> flip to=2 (UINT8); the Where field
t47/t48/t49, the bg-fill t55=Cast(t54)/t56=Mul(i10,t55), and t57=Where -> Pad all inherit u8.
i10 (1,10,1,1) channel mask {0,1} -> u8. output decl -> u8 (free, scorer thresholds >0). 266/266 exp.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

U8 = TensorProto.UINT8

CAST_FLIP = {"t39", "t40", "t41", "t42", "t55"}      # Cast to=10 (f16) -> to=2 (u8)
RECOLOR = {"i10"}                                     # (1,10,1,1) channel mask {0,1}
U8_VI = {"t39", "t40", "t41", "t42", "t47", "t48", "t49", "t55", "t56", "t57"}


def build():
    m = onnx.load("work/best/task183.onnx")
    g = m.graph

    # ensure opset >= 14 (u8 Mul kernel needs it); these ops are all 14-compatible
    for op in m.opset_import:
        if op.domain in ("", "ai.onnx") and op.version < 14:
            op.version = 14

    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] in CAST_FLIP:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8

    keep = []
    for ini in g.initializer:
        if ini.name in RECOLOR:
            arr = numpy_helper.to_array(ini)
            assert np.all(arr == arr.astype(np.int64)), f"{ini.name} not integer: {arr}"
            keep.append(helper.make_tensor(ini.name, U8, list(ini.dims),
                                           arr.astype(np.uint8).flatten().tolist()))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    for vi in g.value_info:
        if vi.name in U8_VI:
            vi.type.tensor_type.elem_type = U8
    g.output[0].type.tensor_type.elem_type = U8     # output free; scorer thresholds >0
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
    onnx.save(m, "/tmp/ng/task183_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task183_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task183.json"))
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

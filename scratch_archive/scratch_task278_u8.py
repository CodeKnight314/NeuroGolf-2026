"""task278 u8 value-chain golf — was 9510. Fixed 18x18 grid; Einsum value plane + Conv neighbour
count + MaxPool dilation overlay.

LOCKS (stay f16/f32): t10=Einsum f32 1296B (value source); t13=Cast(bool->f16) 648B — it is the
**Conv t14 input** (u8 Conv no kernel) so stays f16; t14=Conv f16 648B (Conv output). t15/t19 are
Greater (bool), the masks are bool.
RECOVERS u8 (value/mask chain, ints {0..4}; t11=color+1 with 0 = oog/pad sentinel):
  t11=Cast(t10->u8) [was f16] value plane; t17=Cast(t16->u8) [was f16] -> t18=MaxPool(t17u) (u8 OK);
  t22=Where(t21,i8u,t11u); t23=Pad(t22u,i9) 1800->900 (pad 0 = sentinel ∉[1..10]);
  output=Equal(t23u, i3_u8=[1..10]).
Consts: i3[1..10]/i6=1/i7=3/i8=4 -> u8. i5=0.5 DUAL (t15=Greater(t14 f16,i5) keep f16; t19=Greater(
t18u,i5)) -> split i5u=0 (THRESHOLD COLLAPSE: t18 nonneg int {0,1}, >0.5 ≡ >0). 265/265 expected.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx import numpy_helper as nh

U8 = TensorProto.UINT8

CAST_TO_U8 = {"t11", "t17"}             # t13 NOT here (Conv input -> stays f16)
RECOLOR = {"i3", "i6", "i7", "i8"}
U8_VI = {"t11", "t17", "t18", "t22", "t23"}


def build():
    m = onnx.load("work/best/task278.onnx")
    g = m.graph
    assert any(nd.op_type == "Conv" and "t13" in nd.input for nd in g.node)  # t13 is Conv input

    new = []
    for nd in g.node:
        out = nd.output[0]
        if nd.op_type == "Cast" and out in CAST_TO_U8:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
            new.append(nd)
            continue
        if out == "t19":                # Greater(t18, i5) -> Greater(t18u, i5u)
            nd.input[:] = ["t18", "i5u"]
            new.append(nd)
            continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    keep = []
    for ini in g.initializer:
        if ini.name in RECOLOR:
            a = nh.to_array(ini).astype(np.uint8)
            keep.append(helper.make_tensor(ini.name, U8, list(ini.dims), a.flatten().tolist()))
        else:
            keep.append(ini)            # i5 stays f16 (t15 Greater on Conv-output t14)
    keep.append(helper.make_tensor("i5u", U8, [], [0]))   # >0.5 == >0 for nonneg int t18
    g.ClearField("initializer")
    g.initializer.extend(keep)

    for vi in g.value_info:
        if vi.name in U8_VI:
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
    onnx.save(m, "/tmp/ng/task278_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task278_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task278.json"))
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

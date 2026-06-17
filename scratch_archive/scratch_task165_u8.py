"""task165 u8 value-chain golf — was 15533. Variable-grid net (Conv/Einsum-cored).

LOCKS (stay f16/f32): t19=Einsum f32 1600B (value source); t24=Conv f16, t36=Conv f16 (+t37/t38
MaxPool chain) — Conv outputs, no u8 kernel; t29=ReduceSum f32 0..388 (>255), t33=ReduceSum (no u8
kernel), t32/t31 feed it -> f16; t22 stays f16 (Mul with t38 f16).
RECOVERS u8 (value path, all nonneg ints <=10): t20=Cast(t19->u8) [was f16] value plane; t26u=NEW
Cast(t25->u8) [t26 stays f16 = Conv t36 input -> DUAL split]; t27=Mul(t20u,t26u); t28=ReduceMax(t27u)
(u8 ReduceMax OK); t34=Cast(t33->u8); t35=Sub(t34u,t28u) (range 1..9, NONNEG -> u8 Sub safe);
t44=Where(t43,t35u,t20u); t45=Add(t44u,i6u); t46=Pad(t45u) 1800->900 (pad 0 = sentinel ∉[1..10]);
output=Equal(t46u,i9_u8=[1..10]). Consts i3(Greater t20)/i6(Add)/i9(palette)->u8; i4/i5/i7/i8 f16.
266/266 expected.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx import numpy_helper as nh

U8 = TensorProto.UINT8

CAST_TO_U8 = {"t20", "t34"}              # Cast .->f16 -> .->u8 (t26 NOT here: stays f16 for Conv)
RECOLOR = {"i3", "i6", "i9"}            # consts that pair only with u8 tensors now
U8_VI = {"t20", "t27", "t28", "t34", "t35", "t44", "t45", "t46"}


def build():
    m = onnx.load("work/best/task165.onnx")
    g = m.graph
    # sanity: t26 feeds both a Conv (needs f16) and the Mul t27 (wants u8) -> split
    t26_cons = sorted({nd.op_type for nd in g.node if "t26" in nd.input})
    assert "Conv" in t26_cons, t26_cons

    new = []
    for nd in g.node:
        out = nd.output[0]
        if nd.op_type == "Cast" and out in CAST_TO_U8:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
            new.append(nd)
            continue
        if out == "t26":                # keep f16 for Conv; add u8 sibling for t27=Mul
            new.append(nd)
            new.append(helper.make_node("Cast", ["t25"], ["t26u"], to=U8))
            continue
        if out == "t27":                # Mul(t20, t26) -> Mul(t20u, t26u)
            nd.input[:] = ["t20", "t26u"]
            new.append(nd)
            continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    keep = []
    for ini in g.initializer:
        if ini.name in RECOLOR:         # preserve values, switch dtype -> u8
            a = nh.to_array(ini).astype(np.uint8)
            keep.append(helper.make_tensor(ini.name, U8, list(ini.dims), a.flatten().tolist()))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    t26_shape = None
    for vi in g.value_info:
        if vi.name == "t26":
            t26_shape = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if vi.name in U8_VI:
            vi.type.tensor_type.elem_type = U8     # flip dtype, keep shape
    g.value_info.append(helper.make_tensor_value_info("t26u", U8, t26_shape or [1, 1, 20, 20]))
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
    onnx.save(m, "/tmp/ng/task165_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task165_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task165.json"))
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

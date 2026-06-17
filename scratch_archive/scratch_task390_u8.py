"""task390 u8 partial golf (was 11297). Reflection/symmetry overlay on 15x15.

LOCKS (stay f16/f32): twosF/fivesF=Einsum(input) f32 input-coupling; twos f16 (ReduceSum rowc/colc
+ feeds twosT/twosU/Einsum cone); fives/fivesT/fivesU f16 (fivesU is Einsum reflU input); REF f16
(Einsum input); reflU=Einsum f16. RECOVERS to u8 (post-bool tail): reflUb=Greater(reflU,half) BOOL
decouples -> reflUf=Cast(bool->u8), reflT=Transpose(u8), out5=Where(horiz,reflUf,reflT),
fiv=Mul(five16,out5), boxv=Mul(two16,twosu) [twosu=Cast(twosF->u8) split], Vcolor=Add(boxv,fiv),
Vfin=Add(Vcolor,one16). Drop the now-identity Vu8 cast; Pad reads Vfin. consts two16/five16/one16
->u8, half16 stays f16. 265/265 expected.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8


def build():
    m = onnx.load("work/best/task390.onnx")
    g = m.graph
    new = []
    for nd in g.node:
        out = nd.output[0]
        if out == "twos":               # keep f16 (ReduceSum/Einsum cone); add u8 sibling for boxv
            new.append(nd)
            new.append(helper.make_node("Cast", ["twosF"], ["twosu"], to=U8))
            continue
        if out == "reflUf" and nd.op_type == "Cast":   # Cast(reflUb bool->f16) -> ->u8
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
            new.append(nd)
            continue
        if out == "boxv":               # Mul(two16, twos) -> Mul(two16u, twosu)
            nd.input[:] = ["two16u", "twosu"]
            new.append(nd)
            continue
        if out == "Vfin":               # Add(Vcolor, one16) -> Add(Vcolor, one16u)
            nd.input[:] = ["Vcolor", "one16u"]
            new.append(nd)
            continue
        if out == "Vu8" and nd.op_type == "Cast":      # Vfin already u8 -> drop (identity)
            continue
        if nd.op_type == "Pad":         # Pad(Vu8,...) -> Pad(Vfin,...)
            nd.input[:] = ["Vfin" if i == "Vu8" else i for i in nd.input]
            new.append(nd)
            continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    keep = []
    for ini in g.initializer:
        nm = ini.name
        if nm == "five16":              # u8-exclusive -> recolor in place
            keep.append(helper.make_tensor(nm, U8, list(ini.dims), [5] * int(np.prod(ini.dims) or 1)))
        else:
            keep.append(ini)             # two16/one16 stay f16 (dual-use coord branch)
    # u8 siblings for the dual-use consts
    keep.append(helper.make_tensor("two16u", U8, [], [2]))
    keep.append(helper.make_tensor("one16u", U8, [], [1]))
    g.ClearField("initializer")
    g.initializer.extend(keep)

    u8set = {"reflUf", "reflT", "out5", "fiv", "boxv", "Vcolor", "Vfin"}
    for vi in g.value_info:
        if vi.name in u8set:
            vi.type.tensor_type.elem_type = U8
    g.value_info.append(helper.make_tensor_value_info("twosu", U8, [1, 1, 15, 15]))
    # NOTE: output stays bool here (net ends Pad->padded(u8)->Equal(padded,pal)->output bool)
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
    onnx.save(m, "/tmp/ng/task390_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task390_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task390.json"))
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

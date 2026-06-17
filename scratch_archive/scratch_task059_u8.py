"""task59 u8 value-chain golf — was 4888. Fixed 11x11 grid; keep separators (color5), fill each block
with its most-common non-5 color (block Einsum counts).

LOCKS (stay f16/f32): Vf=Einsum f32 484B (value source); the BLOCK-COUNT Einsum chain — mc(Einsum
input)/cnt(Einsum out)/maxc(ReduceMax)/fc(Einsum input)/fillexp(Einsum out) all stay f16 (Einsum has
no u8 kernel).
RECOVERS u8 (value path, ints {0..10}): V=Cast(Vf->u8) [was f16]; sep=Cast(sep_b->u8) [was f16];
nsep=Sub(one,sep); vnon5=Mul(V,nsep); C=ReduceMax(vnon5) (u8 OK); sep5=Mul(sep,five);
cf=Mul(**fillexp_u8**,C) [INSERT Cast(fillexp f16->u8); fillexp∈{0,1}]; Vout=Add(sep5,cf);
Vp1=Add(Vout,one); Vp1r=Reshape. The final Pad is ALREADY u8 (Vu=Cast->u8, padded u8 900B) -> DROP
the now-identity Vu cast, Pad reads Vp1r. Consts five/one -> u8 (palp1 already u8 [1..10], pad 0 =
sentinel ∉[1..10]). 266/266 expected.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8

CAST_TO_U8 = {"V", "sep"}               # mc/fc NOT here (Einsum inputs -> stay f16)
RECOLOR = {"five", "one"}
U8_VI = {"V", "sep", "nsep", "vnon5", "C", "sep5", "cf", "Vout", "Vp1", "Vp1r"}


def build():
    m = onnx.load("work/best/task059.onnx")
    g = m.graph
    new = []
    for nd in g.node:
        out = nd.output[0]
        if nd.op_type == "Cast" and out in CAST_TO_U8:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
            new.append(nd)
            continue
        if out == "cf":                 # Mul(fillexp, C) -> Mul(fillexp_u8, C); inject cast first
            new.append(helper.make_node("Cast", ["fillexp"], ["fillexp_u8"], to=U8))
            nd.input[:] = ["fillexp_u8", "C"]
            new.append(nd)
            continue
        if out == "Vu" and nd.op_type == "Cast":   # Vp1r already u8 -> drop identity cast
            continue
        if nd.op_type == "Pad":         # Pad(Vu,...) -> Pad(Vp1r,...)
            nd.input[:] = ["Vp1r" if i == "Vu" else i for i in nd.input]
            new.append(nd)
            continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    keep = []
    for ini in g.initializer:
        if ini.name in RECOLOR:
            v = {"five": 5, "one": 1}[ini.name]
            keep.append(helper.make_tensor(ini.name, U8, [], [v]))
        else:
            keep.append(ini)            # palp1 already u8; w10/E/BR/BC float (Einsum)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    fshape = None
    for vi in g.value_info:
        if vi.name == "fillexp":
            fshape = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if vi.name in U8_VI:
            vi.type.tensor_type.elem_type = U8
    g.value_info.append(helper.make_tensor_value_info("fillexp_u8", U8, fshape or [1, 11, 11]))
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
    onnx.save(m, "/tmp/ng/task059_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task059_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task059.json"))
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

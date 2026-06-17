"""task012 u8 value-tail golf (was 7391). Conv-cored (3 Convs) -> u8 the post-Conv value tail.

LOCKED (stay f16/f32): V=Einsum(input,...) input-coupling f32; nzf/ncount (Conv), Acf/Astamp/
Bstamp (Conv) — Conv has NO u8 kernel; present/prk/csum (input-coupling + ReduceSum). The colour
scalars Aval=ReduceMax(VA) and Bval=Sub(csum16,Aval) bridge the f16 csum chain so stay f16.
U8 TAIL: the stamp masks AsF/BsF ({0,1}) + the output assembly pa/pb/outV/Vp1/padded ([0,10]).
Flip AsF/BsF Cast->u8; INSERT AvalU=Cast(Aval->u8), BvalU=Cast(Bval->u8) at the pa/pb boundary
(Aval/Bval in [1,9] exact ints); rewire pa=Mul(AsF,AvalU), pb=Mul(BsF,BvalU). one16/palp1->u8.
range_probe: every tail tensor non-neg int <=10. padded 1800->900 + 5 small planes 288->144 each.
Byte-exact (Conv math untouched, colours value-preserved). 265/265.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8


def build():
    m = onnx.load("work/best/task012.onnx")
    g = m.graph
    new_nodes = []
    for nd in g.node:
        out = nd.output[0]
        if nd.op_type == "Cast" and out in ("AsF", "BsF"):
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
            new_nodes.append(nd)
            continue
        if out == "Aval":
            new_nodes.append(nd)
            new_nodes.append(helper.make_node("Cast", ["Aval"], ["AvalU"], to=U8))
            continue
        if out == "Bval":
            new_nodes.append(nd)
            new_nodes.append(helper.make_node("Cast", ["Bval"], ["BvalU"], to=U8))
            continue
        if out == "pa":
            nd.input[:] = ["AsF", "AvalU"]
            new_nodes.append(nd)
            continue
        if out == "pb":
            nd.input[:] = ["BsF", "BvalU"]
            new_nodes.append(nd)
            continue
        new_nodes.append(nd)
    g.ClearField("node")
    g.node.extend(new_nodes)

    keep = []
    for ini in g.initializer:
        if ini.name == "one16":
            keep.append(helper.make_tensor("one16", U8, list(ini.dims), [1]))
        elif ini.name == "palp1":
            keep.append(helper.make_tensor("palp1", U8, [1, 10, 1, 1], list(range(1, 11))))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    u8set = {"AsF", "BsF", "pa", "pb", "outV", "Vp1", "padded"}
    for vi in g.value_info:
        if vi.name in u8set:
            vi.type.tensor_type.elem_type = U8
    g.value_info.append(helper.make_tensor_value_info("AvalU", U8, [1, 1, 1, 1]))
    g.value_info.append(helper.make_tensor_value_info("BvalU", U8, [1, 1, 1, 1]))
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
    onnx.save(m, "/tmp/ng/task012_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task012_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task012.json"))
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

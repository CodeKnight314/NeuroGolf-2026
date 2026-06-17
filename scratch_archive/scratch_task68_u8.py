"""task68 u8 value-chain golf — was 3387. Unique-color cell -> 3x3 ring of 2 (center kept). FIXED
10x10. Value-plane Equal-locate; the tail (outU/padded) is ALREADY u8 — this golfs the 7 middle
(1,1,10,10) f16 planes to u8.

LOCKS (stay f32/f16): V32=Einsum f32 400B (value source, Einsum out); the tiny index chain
counts/isU0f/isU/uvalC (uvalC is a ReduceSum INPUT -> f16-locked, ~80B total, off value path).
RECOVERS u8 (value path, ints 0..9 / {0,1}): V=Cast(V32->u8) [was f16]; ucell=Cast(ucellb->u8);
ring=MaxPool(ucell) (u8 OK); ringonly=Sub(ring,ucell) (nonneg, ring>=ucell); v2=Mul(ringonly,two);
vc=Mul(ucell,uval_u8); outval=Add(v2,vc). INSERT uval_u8=Cast(uval->u8) (uval is ReduceSum out f16;
feeds BOTH Equal(V,.) and Mul(ucell,.)); recolor 'two'->u8. outU=Cast(outval->u8) now identity-keep.
266/266 expected. Virgin net (missing from canon) -> revert-safe.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

U8 = TensorProto.UINT8

CAST_FLIP = {"V", "ucell"}              # Cast to=10 (f16) -> to=2 (u8)
RECOLOR = {"two"}
U8_VI = {"V", "ucell", "ring", "ringonly", "v2", "vc", "outval"}


def build():
    m = onnx.load("work/best/task068.onnx")
    g = m.graph
    new = []
    inserted = False
    for nd in g.node:
        out = nd.output[0]
        if nd.op_type == "Cast" and out in CAST_FLIP:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
            new.append(nd)
            continue
        if out == "ucellb":            # Equal(V, uval) -> Equal(V, uval_u8); inject the cast once
            if not inserted:
                new.append(helper.make_node("Cast", ["uval"], ["uval_u8"], to=U8))
                inserted = True
            nd.input[:] = ["V", "uval_u8"]
            new.append(nd)
            continue
        if out == "vc":                # Mul(ucell, uval) -> Mul(ucell, uval_u8)
            nd.input[:] = ["ucell", "uval_u8"]
            new.append(nd)
            continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    keep = []
    for ini in g.initializer:
        if ini.name in RECOLOR:
            arr = numpy_helper.to_array(ini)
            assert np.all(arr == arr.astype(np.int64)), f"{ini.name} not int: {arr}"
            keep.append(helper.make_tensor(ini.name, U8, list(ini.dims),
                                           arr.astype(np.uint8).flatten().tolist()))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    for vi in g.value_info:
        if vi.name in U8_VI:
            vi.type.tensor_type.elem_type = U8
    g.value_info.append(helper.make_tensor_value_info("uval_u8", U8, [1, 1, 1, 1]))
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
    onnx.save(m, "/tmp/ng/task68_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task68_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task068.json"))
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

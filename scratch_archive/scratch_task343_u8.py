"""task343 u8 golf (was 6836). 168-node net but the VALUE chain is tiny & clean: the 31 ReduceSums
+ ArgMax + Mod are ALL in the INDEX chain (t222->ArgMax->Add->Mod->t225), separate from the value
plane. Value plane: t12=Einsum(input) f32 [1,1,5,15] -> t13=Cast -> t226=Gather(t13,t225) ->
t227=Pad [1,1,30,30] 1800B -> output=Equal(t227,i4). t226 in [1,10] = color+1 (0 = free pad/out-of
-grid sentinel). u8: t13 is DUAL-USE (ReduceMax t18 + Gather) -> SPLIT: keep t13 f16, add
t13u=Cast(t12->u8) for the Gather; t226/t227 inherit u8; Pad default value 0 (u8); palette i4->u8.
Pad 1800->900 + t226 150->75. 265/265 expected.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8


def build():
    m = onnx.load("work/best/task343.onnx")
    g = m.graph
    new = []
    for nd in g.node:
        out = nd.output[0]
        if out == "t13":                # keep f16 (ReduceMax t18); add u8 sibling for Gather
            new.append(nd)
            new.append(helper.make_node("Cast", ["t12"], ["t13u"], to=U8))
            continue
        if out == "t226":               # Gather(t13, t225) -> Gather(t13u, t225)
            nd.input[:] = ["t13u", "t225"]
            new.append(nd)
            continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    keep = []
    for ini in g.initializer:
        if ini.name == "i4":            # palette [1..10] f16 -> u8 (u8-exclusive)
            keep.append(helper.make_tensor("i4", U8, list(ini.dims), list(range(1, 11))))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    for vi in g.value_info:
        if vi.name in ("t226", "t227"):
            vi.type.tensor_type.elem_type = U8
    g.value_info.append(helper.make_tensor_value_info("t13u", U8, [1, 1, 5, 15]))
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
    onnx.save(m, "/tmp/ng/task343_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task343_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task343.json"))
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

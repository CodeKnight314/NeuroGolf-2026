"""task359 u8 value-chain golf — was 8068. Pick dominant row/col color (ArgMax) over the bigger axis,
fill the in-grid region, -1 elsewhere.

LOCKS (stay f32): cc/cr=ReduceSum f32 1200B (per-channel col/row sums); ccm/crm=ReduceMax; colscore/
rowscore=ReduceSum f32 (39..349 >255); rowfill/colfill=ReduceSum f32 — all ReduceSum (no u8 kernel)
and off the value path (feed Greater→bool selectors).
RECOVERS u8 (value plane, colors 0..9): crcf=Cast(crc->u8)/cccf=Cast(ccc->u8) [were f16] from the two
ArgMax (i64, vals 0..9); selc=Where(selrow,crcf_u8,cccf_u8) 1800->900; selm=Where(ingrid,selc_u8,
**sent99**) 1800->900 — NEGATIVE-SENTINEL SWAP: neg1=-1 -> u8 99 (both miss pal=[0..9] in the final
Equal, byte-exact); output=Equal(selm_u8, pal_u8=[0..9]). half32 stays f32 (Greater on f32 fills).
265/265 expected.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8

CAST_TO_U8 = {"crcf", "cccf"}
U8_VI = {"crcf", "cccf", "selc", "selm"}


def build():
    m = onnx.load("work/best/task359.onnx")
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
        if out == "selm":               # Where(ingrid, selc, neg1) -> Where(ingrid, selc, sent99)
            nd.input[:] = ["ingrid", "selc", "sent99"]
            new.append(nd)
            continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    keep = []
    for ini in g.initializer:
        if ini.name == "neg1":
            continue                    # now unused (replaced by sent99)
        if ini.name == "pal":
            keep.append(helper.make_tensor("pal", U8, list(ini.dims), list(range(0, 10))))
        else:
            keep.append(ini)            # half32 stays f32
    keep.append(helper.make_tensor("sent99", U8, [], [99]))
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
    onnx.save(m, "/tmp/ng/task359_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task359_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task359.json"))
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

"""task019 u8 value-chain golf (was 4882). 2x block-tile + diagonal-8 dilation.

SURGICAL dtype edit of the verified-baseline net (work/best/task019.onnx) — keeps the
Einsum value plane (V0 f32, input-coupling locked), the row/col index-computation chain,
the diag Conv (cmaskf f16, Conv has no u8 kernel) and the final Pad+Equal byte-identical.
Only the VALUE/SELECT chain (V0h, Vr, Vt, Vfin) is retyped f16->u8: these carry integer
color+1 values in {0..10} and {0,1} masks => u8-exact. The trailing Vu8=Cast(Vfin) is then
redundant (Vfin is already u8) and dropped; Vfin feeds Pad directly. Pad default value 0
dodges palette [1..10]; ORT u8 Pad/Gather/Greater/Equal/Where all confirmed at opset 14.

Savings: V0h/Vr/Vt/Vfin 288->144 each (-576) + drop Vu8 (-144) = -720B. est ~4162 (+0.16).
Byte-exact dtype-only golf of the verified baseline => hidden-correct.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8


def build():
    m = onnx.load("work/best/task019.onnx")
    g = m.graph

    # 1. V0h Cast -> u8
    for nd in g.node:
        if nd.output[0] == "V0h":
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8

    # 2/3/4. swap f16 consts for u8 on the now-u8 value chain
    for nd in g.node:
        if nd.output[0] == "cmask":   # Greater(Vt, 1.5) -> Greater(Vt_u8, 1)
            nd.input[:] = ["thr1u8" if i == "onehalf16" else i for i in nd.input]
        if nd.output[0] == "empty":   # Equal(Vt, 1)
            nd.input[:] = ["thr1u8" if i == "one16" else i for i in nd.input]
        if nd.output[0] == "Vfin":    # Where(is8, 9, Vt) both branches u8
            nd.input[:] = ["nineu8" if i == "nine16" else i for i in nd.input]

    # 5. drop Vu8 Cast; rewire Pad input Vu8 -> Vfin
    newnodes = []
    for nd in g.node:
        if nd.output[0] == "Vu8":
            continue
        if nd.op_type == "Pad":
            nd.input[:] = ["Vfin" if i == "Vu8" else i for i in nd.input]
        newnodes.append(nd)
    g.ClearField("node")
    g.node.extend(newnodes)

    # 6. add u8 consts, drop now-unused f16 consts
    g.initializer.append(helper.make_tensor("thr1u8", U8, [], [1]))
    g.initializer.append(helper.make_tensor("nineu8", U8, [], [9]))
    keep = [ini for ini in g.initializer if ini.name not in ("onehalf16", "one16", "nine16")]
    g.ClearField("initializer")
    g.initializer.extend(keep)

    # 7. retype value_info; drop Vu8's value_info
    for vi in g.value_info:
        if vi.name in ("V0h", "Vr", "Vt", "Vfin"):
            vi.type.tensor_type.elem_type = U8
    keepvi = [vi for vi in g.value_info if vi.name != "Vu8"]
    g.ClearField("value_info")
    g.value_info.extend(keepvi)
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
    onnx.save(m, "/tmp/ng/task019_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task019_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task019.json"))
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

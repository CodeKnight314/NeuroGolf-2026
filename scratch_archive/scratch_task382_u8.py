"""task382 u8 ONE-HOT-OUTPUT COLLAPSE (r141 lever) — was 25654.

The value plane t95 is f16-LOCKED (Max t85 upstream → t87 → t94 → t95 all f16; u8 Max has no kernel),
range 0..208 (in-grid colors 0..9 + sentinels >=10). The TAIL is the fat one-hot:
  t96 = Equal(t95, i19=[0..9])  -> bool [1,10,20,20] = 4000B
  output = Pad(t96, i18)        -> [1,10,30,30]
COLLAPSE to pad-the-value-plane:
  t95u = Cast(t95 -> u8)                       [1,1,20,20]  400B  (0..208 exact in u8)
  t95p = Pad(t95u, i18, sent=99)               [1,1,30,30]  900B  (99 sentinel ∉ [0..9])
  output = Equal(t95p, i19_u8=[0..9])          [1,10,30,30] bool (free, writes output)
Saves t96 4000B, adds t95u 400 + t95p 900 = net ~-2700B. i19 includes 0 (a real color) so the
pad MUST use a >=10 sentinel (99), NOT 0. Byte-exact: per-cell one-hot is identical; pad region and
the in-grid >=10 sentinels both miss [0..9] -> all-zero, same as the bool-Pad-with-0. 286/286 expect.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8


def build():
    m = onnx.load("work/best/task382.onnx")
    g = m.graph
    # confirm t95 only feeds t96
    cons = [nd for nd in g.node if "t95" in nd.input]
    assert all(nd.output[0] == "t96" for nd in cons), [n.output[0] for n in cons]

    new = []
    for nd in g.node:
        out = nd.output[0]
        if out == "t96":                # drop the fat one-hot Equal
            continue
        if out == "output":             # was Pad(t96, i18); rebuild as value-plane collapse
            new.append(helper.make_node("Cast", ["t95"], ["t95u"], to=U8))
            new.append(helper.make_node("Pad", ["t95u", "i18", "sent99"], ["t95p"]))
            new.append(helper.make_node("Equal", ["t95p", "i19"], ["output"]))
            continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    keep = []
    for ini in g.initializer:
        if ini.name == "i19":           # palette [0..9] f16 -> u8
            keep.append(helper.make_tensor("i19", U8, list(ini.dims), list(range(0, 10))))
        else:
            keep.append(ini)
    keep.append(helper.make_tensor("sent99", U8, [], [99]))   # pad sentinel ∉ [0..9]
    g.ClearField("initializer")
    g.initializer.extend(keep)

    # drop stale t96 value_info, add the two new u8 tensors
    vis = [vi for vi in g.value_info if vi.name != "t96"]
    g.ClearField("value_info")
    g.value_info.extend(vis)
    g.value_info.append(helper.make_tensor_value_info("t95u", U8, [1, 1, 20, 20]))
    g.value_info.append(helper.make_tensor_value_info("t95p", U8, [1, 1, 30, 30]))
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
    onnx.save(m, "/tmp/ng/task382_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task382_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task382.json"))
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

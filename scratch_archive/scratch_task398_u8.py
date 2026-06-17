"""task398 u8 value-chain golf (was 5937). Top-row colour pattern -> banded fill.

Two [1,1,30,30] f16 planes dominate: t23 = Gather(Pad(value), i6) and t28 = Where(rangemask,
t23, sentinel). Both carry integer colours {0..9} + a no-match sentinel and are built only by
Pad/Gather/Where (data-movement/select). The value plane traces to t12 = Einsum(input, [0..9],
selector) = exact top-row colours -> t13 = Cast. The coordinate/range branch (Sub/Less -> bool
t27) is separate and untouched.

Surgical dtype edit of the verified-baseline net: cast t13 f16->u8 (exact integers); t22/t23/t28
inherit u8 through Pad/Gather/Where. The Where else-value i11 is NaN (a no-match sentinel) -> swap
for u8 100 (Equal(100,[0..9]) == all-false, byte-identical). Palette i5 -> u8. output = Equal(t28
u8, i5 u8). Savings: t23 1800->900 + t28 1800->900 + t13/t22 = -1889B. est ~4048 (+0.38).
Byte-exact dtype-only golf => hidden-correct. u8 Pad/Gather/Where/Equal all OK @opset 14.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8


def build():
    m = onnx.load("work/best/task398.onnx")
    g = m.graph

    # 1. t13 Cast f16 -> u8 (top-row colour value plane, exact integers 0..9)
    for nd in g.node:
        if nd.output[0] == "t13":
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8

    # 2. swap NaN sentinel i11 -> u8 100; palette i5 -> u8
    keep = []
    for ini in g.initializer:
        if ini.name == "i11":
            keep.append(helper.make_tensor("i11", U8, [1], [100]))
        elif ini.name == "i5":
            keep.append(helper.make_tensor("i5", U8, [1, 10, 1, 1], list(range(10))))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    # 3. retype value_info on the now-u8 value chain
    for vi in g.value_info:
        if vi.name in ("t13", "t22", "t23", "t28"):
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
    onnx.save(m, "/tmp/ng/task398_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task398_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task398.json"))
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

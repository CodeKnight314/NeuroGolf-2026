"""task269 u8 value-chain golf (was 3576). 3x3 motif nearest-neighbour upscale to grid.

The value plane t36 = Gather(Gather(t24, rIdx), cIdx) [1,1,30,30] f16 = 1800B dominates the
net, but it carries integer colours {0..9} + pad sentinel 100 and is built purely by Gather
(data-movement, dtype-free on the index) from t24 = Pad(Cast(Conv value plane)). The index
chain (Div/Floor/Min/Cast->i32 of coord ramps i10/i11 by scale t20) is SEPARATE and stays f16.

Surgical dtype edit of the verified-baseline net (work/best/task269.onnx): cast t23 f16->u8
(Conv output is exact integers via one-hot . [0..9]), so t24/t35/t36 inherit u8 through the
Gathers; swap pad value i9 (100) and palette i14 ([0..9]) to u8. Equal(t36 u8, i14 u8)->output.
Savings: t36 1800->900, t35 240->120, t24 32->16, t23 18->9 = -1045B. est ~2531 (+0.35).
Byte-exact dtype-only golf => hidden-correct. u8 Conv-Cast/Pad/Gather/Equal all OK @opset 14.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8


def build():
    m = onnx.load("work/best/task269.onnx")
    g = m.graph

    # 1. t23 Cast f16 -> u8 (Conv color plane, exact integers 0..9)
    for nd in g.node:
        if nd.output[0] == "t23":
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8

    # 2. swap pad sentinel i9 (100) and palette i14 ([0..9]) to u8
    keep = []
    for ini in g.initializer:
        if ini.name == "i9":
            keep.append(helper.make_tensor("i9", U8, [], [100]))
        elif ini.name == "i14":
            keep.append(helper.make_tensor("i14", U8, [1, 10, 1, 1], list(range(10))))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    # 3. retype value_info on the now-u8 value chain
    for vi in g.value_info:
        if vi.name in ("t23", "t24", "t35", "t36"):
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
    onnx.save(m, "/tmp/ng/task269_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task269_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task269.json"))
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

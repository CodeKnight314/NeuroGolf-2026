"""task156 u8 value-chain golf (was 4459). Size-fill / value-plane select.

t47 = Pad(t46) [1,1,30,30] f16 = 1800B dominates; the value chain (t16 base value plane ->
t40/t41 colour selects -> t45/t46 Where -> t47 Pad) holds integer colours (palette i3=[1..10])
and is built only by Where/Pad (select/data-movement). f16->u8 halves t47 (and t45/t46).

SAFETY: keep t16 = Cast(t15 f32 -> f16) as the f32->f16 ROUNDING boundary (f32->u8 truncates,
which would break if the einsum value is 4.9999...; f16 rounds to the exact integer). Insert
t16u = Cast(t16 f16 -> u8) (exact, t16 is now an exact integer) and route the value chain in u8.
The Conv branch (t18 = Cast(t17 bool -> f16) -> Conv) is untouched: t17 = Equal(t16 f16, i9 f16)
stays f16->bool, so the Conv stays f16 (no u8 Conv kernel). i7/i8 (Where colours) + i3 (palette)
-> u8; i9/i10/i14 stay f16 (Conv-branch / coordinate).
Savings: t47 1800->900 + t45/t46 200->100 each - t16u 100 = ~-1000B. est ~3460 (+0.26).
Byte-exact dtype-only golf => hidden-correct. u8 Where/Pad/Equal all OK @opset 14.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8


def build():
    m = onnx.load("work/best/task156.onnx")
    g = m.graph

    # insert t16u = Cast(t16 -> u8) right after t16
    newnodes = []
    for nd in g.node:
        newnodes.append(nd)
        if nd.output[0] == "t16":
            newnodes.append(helper.make_node("Cast", ["t16"], ["t16u"], to=U8))
    # rewire t45's t16 operand -> t16u
    for nd in newnodes:
        if nd.output[0] == "t45":
            nd.input[:] = ["t16u" if i == "t16" else i for i in nd.input]
    g.ClearField("node")
    g.node.extend(newnodes)

    # colour/palette consts -> u8
    keep = []
    for ini in g.initializer:
        if ini.name == "i7":
            keep.append(helper.make_tensor("i7", U8, [], [2]))
        elif ini.name == "i8":
            keep.append(helper.make_tensor("i8", U8, [], [3]))
        elif ini.name == "i3":
            keep.append(helper.make_tensor("i3", U8, [1, 10, 1, 1], list(range(1, 11))))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    # retype value chain to u8; declare t16u
    for vi in g.value_info:
        if vi.name in ("t40", "t41", "t45", "t46", "t47"):
            vi.type.tensor_type.elem_type = U8
    g.value_info.append(helper.make_tensor_value_info("t16u", U8, [1, 1, 10, 10]))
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
    onnx.save(m, "/tmp/ng/task156_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task156_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task156.json"))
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

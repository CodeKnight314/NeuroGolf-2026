"""task345 u8 golf (was 4828). RAMP-SHIFT unlocks the negative comparison -> whole value chain u8.

KEY: baseCb=Greater(rowIdx, Reff) with Reff=ficRp1-1 in [-1,6] NEGATIVE forced rowIdx f16. For
INTEGER rowIdx,ficRp1: rowIdx > ficRp1-1  <=>  rowIdx >= ficRp1 (structural identity, hidden-safe).
Rewrite baseCb=GreaterOrEqual(rowIdx, ficRp1), DROP Reff/Sub -> rowIdx & the whole head
(fiveF/fiveInCol/Rplane/R/Rp1/ficRp1) + value tail go u8. Only the Einsum branch
(deflf/hasDefl/deflMasked/deflShift) stays f16 (Einsum has no u8 kernel); bridge via
fiveInColF=Cast(fiveInCol->f16) in, deflShiftU=Cast(deflShift->u8) out. seed dual-use -> seedU(u8
value) + seedF(f16 Einsum). Consts rowIdx/one/two/five/half->u8 (half->0 threshold collapse).
266/266 expected byte-exact.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8
F16 = TensorProto.FLOAT16


def build():
    m = onnx.load("work/best/task345.onnx")
    g = m.graph
    new = []
    for nd in g.node:
        out = nd.output[0]
        if out == "fiveF":          # Cast(five32->f16) -> u8
            new.append(helper.make_node("Cast", ["five32"], ["fiveF"], to=U8))
            continue
        if out == "seedF":          # keep f16 seedF for Einsum branch; add seedU for value
            new.append(nd)
            new.append(helper.make_node("Cast", ["seed32"], ["seedU"], to=U8))
            continue
        if out == "fiveInCol":      # ReduceMax(fiveF u8) -> u8; add f16 bridge for hasDefl
            new.append(nd)
            new.append(helper.make_node("Cast", ["fiveInCol"], ["fiveInColF"], to=F16))
            continue
        if out == "Reff":           # DROP (Sub ficRp1-1 gone)
            continue
        if out == "baseCb":         # Greater(rowIdx,Reff) -> GreaterOrEqual(rowIdx,ficRp1)
            new.append(helper.make_node("GreaterOrEqual", ["rowIdx", "ficRp1"], ["baseCb"]))
            continue
        if out in ("baseCf", "lit2") and nd.op_type == "Cast":   # Cast(bool->f16) -> ->u8
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
            new.append(nd)
            continue
        if out == "baseC":          # Mul(baseCf, seedF) -> Mul(baseCf, seedU)
            nd.input[:] = ["baseCf", "seedU"]
            new.append(nd)
            continue
        if out == "hasDefl":        # Mul(seedF f16, fiveInColF f16) -> f16 (Einsum branch)
            nd.input[:] = ["seedF", "fiveInColF"]
            new.append(nd)
            continue
        if out == "deflShift":      # Einsum f16 -> add deflShiftU bridge to u8
            new.append(nd)
            new.append(helper.make_node("Cast", ["deflShift"], ["deflShiftU"], to=U8))
            continue
        if out == "lit2raw":        # Add(baseC u8, deflShiftU u8) -> u8
            nd.input[:] = ["baseC", "deflShiftU"]
            new.append(nd)
            continue
        if out == "outU":           # Cast(outval->u8) now identity -> drop, Pad reads outval
            continue
        if out == "padded":         # Pad(outU,...) -> Pad(outval,...)
            nd.input[:] = ["outval" if i == "outU" else i for i in nd.input]
            new.append(nd)
            continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    # init dtype flips: rowIdx/one/two/five -> u8 (small ints); half -> u8 0 (threshold collapse)
    keep = []
    for ini in g.initializer:
        nm = ini.name
        if nm == "rowIdx":
            keep.append(helper.make_tensor("rowIdx", U8, [1, 1, 10, 1], list(range(10))))
        elif nm == "one":
            keep.append(helper.make_tensor("one", U8, [], [1]))
        elif nm == "two":
            keep.append(helper.make_tensor("two", U8, [], [2]))
        elif nm == "five":
            keep.append(helper.make_tensor("five", U8, [], [5]))
        elif nm == "half":
            keep.append(helper.make_tensor("half", U8, [], [0]))   # >0.5 == >0 for non-neg ints
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    # retype value_info
    u8set = {"fiveF", "seedU", "fiveInCol", "Rplane", "R", "Rp1", "ficRp1", "baseCf",
             "baseC", "v5", "notfive", "lit2", "lit2x2", "v2", "outval",
             "deflShiftU", "lit2raw"}
    for vi in g.value_info:
        if vi.name in u8set:
            vi.type.tensor_type.elem_type = U8
    g.value_info.append(helper.make_tensor_value_info("seedU", U8, [1, 1, 1, 10]))
    g.value_info.append(helper.make_tensor_value_info("fiveInColF", F16, [1, 1, 1, 10]))
    g.value_info.append(helper.make_tensor_value_info("deflShiftU", U8, [1, 1, 10, 10]))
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
    onnx.save(m, "/tmp/ng/task345_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task345_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task345.json"))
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

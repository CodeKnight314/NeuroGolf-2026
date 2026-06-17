"""task226 u8 golf (was 4759). Frame/separator fill on 10x10. opset 17 (u8 arith OK >=14).

The CumSum/ReduceSum spine (row/col separators) is ALL small reduced tensors -> KEEP f16 (incl. the
f16 CumSum, which this banked net uses & ORT runs fine). u8 the BIG value/mask mass: bg__h16, the
3 Where fill-rects (top_left/bottom_right/mid_raw), fill1/2/3, fill_any_sum/clip, bg_out, and
out10 [1,6,10,10] 1200B. SPLITS: c5 dual-use -> c5__h16 f16 (feeds row/col ReduceSum) + c5u u8
(out10 value channel); zero dual-use -> zero f16 (Equal vs f16 row_cum/col_cum) + zerou u8
(Where-else / Greater / Pad cval). Sum(fill1,fill2,fill3) float-only -> two u8 Adds. 264/264 exp.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8


def build():
    m = onnx.load("work/best/task226.onnx")
    g = m.graph
    FLIP = {"bg__h16", "left_cols", "right_cols", "mid_cols", "fill_any_clip"}  # Cast(*->f16)->u8
    new = []
    for nd in g.node:
        out = nd.output[0]
        if nd.op_type == "Cast" and out in FLIP:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
            new.append(nd)
            continue
        if out == "c5__h16":            # keep f16 (ReduceSum spine); add u8 sibling for out10
            new.append(nd)
            new.append(helper.make_node("Cast", ["c5"], ["c5u"], to=U8))
            continue
        if out in ("top_left_raw", "bottom_right_raw", "mid_raw"):  # Where else zero -> zerou
            nd.input[:] = [nd.input[0], nd.input[1], "zerou"]
            new.append(nd)
            continue
        if out == "fill_any_sum_2":     # Sum(fill1,fill2,fill3) -> Add(Add(fill1,fill2),fill3)
            new.append(helper.make_node("Add", ["fill1", "fill2"], ["fill_12_u8"]))
            new.append(helper.make_node("Add", ["fill_12_u8", "fill3"], ["fill_any_sum_2"]))
            continue
        if out == "fill_any_gt":        # Greater(sum, zero) -> zerou
            nd.input[:] = ["fill_any_sum_2", "zerou"]
            new.append(nd)
            continue
        if out == "out10":              # Concat: zero10->zero10u, c5__h16->c5u
            nd.input[:] = [("zero10u" if i == "zero10" else ("c5u" if i == "c5__h16" else i))
                           for i in nd.input]
            new.append(nd)
            continue
        if nd.op_type == "Pad":         # Pad cval zero -> zerou
            nd.input[:] = [nd.input[0], nd.input[1], "zerou"]
            new.append(nd)
            continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    keep = []
    for ini in g.initializer:
        if ini.name == "zero10":
            keep.append(helper.make_tensor("zero10u", U8, list(ini.dims),
                                           [0] * int(np.prod(ini.dims))))
        else:
            keep.append(ini)
    keep.append(helper.make_tensor("zerou", U8, [1], [0]))
    g.ClearField("initializer")
    g.initializer.extend(keep)

    u8set = {"bg__h16", "left_cols", "right_cols", "mid_cols", "top_left_raw",
             "bottom_right_raw", "mid_raw", "fill1", "fill2", "fill3", "fill_any_sum_2",
             "fill_any_clip", "bg_out", "out10"}
    for vi in g.value_info:
        if vi.name in u8set:
            vi.type.tensor_type.elem_type = U8
    g.value_info.append(helper.make_tensor_value_info("c5u", U8, [1, 1, 10, 10]))
    g.value_info.append(helper.make_tensor_value_info("fill_12_u8", U8, [1, 1, 10, 10]))
    for o in g.output:
        if o.name == "output":
            o.type.tensor_type.elem_type = U8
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
    onnx.save(m, "/tmp/ng/task226_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task226_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task226.json"))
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

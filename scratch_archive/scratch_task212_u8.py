"""task212 u8 partial golf (was 8330). Same frame-fill family as 226 but CumSums on FULL planes.

FULL-PLANE CumSum lock: c1_up_raw=CumSum(c1_above), c2_down_raw=CumSum(c2_below) on [1,1,10,10] ->
c1_above/c2_below + their cone (c1__h16/c2__h16/below/not_sep/c5__h16/c1_below/c2_below) are f16
LOCKED. The post-bool OUTPUT ASSEMBLY recovers to u8: c1_up_bool/c2_down_bool=Greater(cumsum,0)
[BOOL decouples]. u8: c1_up_masked/c2_up_masked (Cast bool->u8), c1_down_masked/c2_down_masked
(Where belowu,zerou), out1/out2_sum (Sum->Add), out1/out2_clip, any_color_sum/clip, bg, out10
[1,6,10,10] 1200B. SPLITS: belowu=Cast(below->u8) for the down Wheres; c5u=Cast(c5->u8) for
out10/any_color; canvas10u for bg. consts zero->zerou, zero10->zero10u. 264/264 expected.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8


def build():
    m = onnx.load("work/best/task212.onnx")
    g = m.graph
    FLIP = {"c1_up_masked", "c2_up_masked", "out1_clip", "out2_clip", "any_color_clip"}
    new = []
    for nd in g.node:
        out = nd.output[0]
        if nd.op_type == "Cast" and out in FLIP:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
            new.append(nd)
            continue
        if out == "below":              # keep f16 (CumSum cone); add belowu for down Wheres
            new.append(nd)
            new.append(helper.make_node("Cast", ["below"], ["belowu"], to=U8))
            continue
        if out == "c5__h16":            # keep f16 (not_sep/ReduceSum); add c5u for out10/any
            new.append(nd)
            new.append(helper.make_node("Cast", ["c5"], ["c5u"], to=U8))
            continue
        if out in ("c1_down_masked", "c2_down_masked"):   # Where(bool, below, _bmwz)->belowu,zerou
            nd.input[:] = [nd.input[0], "belowu", "zerou"]
            new.append(nd)
            continue
        if out == "out1_sum_1":         # Sum(c1_up_masked,c1_down_masked) -> Add
            new.append(helper.make_node("Add", ["c1_up_masked", "c1_down_masked"], ["out1_sum_1"]))
            continue
        if out == "out2_sum_1":
            new.append(helper.make_node("Add", ["c2_up_masked", "c2_down_masked"], ["out2_sum_1"]))
            continue
        if out == "any_color_sum_2":    # Sum(out1_clip,out2_clip,c5__h16) -> Add(Add(..),c5u)
            new.append(helper.make_node("Add", ["out1_clip", "out2_clip"], ["any_12_u8"]))
            new.append(helper.make_node("Add", ["any_12_u8", "c5u"], ["any_color_sum_2"]))
            continue
        if out in ("out1_gt", "out2_gt", "any_color_gt"):   # Greater(sum, zero) -> zerou
            nd.input[:] = [nd.input[0], "zerou"]
            new.append(nd)
            continue
        if out == "bg":                 # Sub(canvas10, any_color_clip) -> canvas10u
            nd.input[:] = ["canvas10u", "any_color_clip"]
            new.append(nd)
            continue
        if out == "out10":              # Concat: zero10->zero10u, c5__h16->c5u
            nd.input[:] = [("zero10u" if i == "zero10" else ("c5u" if i == "c5__h16" else i))
                           for i in nd.input]
            new.append(nd)
            continue
        if nd.op_type == "Pad":         # Pad cval -> zerou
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
        elif ini.name == "canvas10":
            arr = np.asarray(onnx.numpy_helper.to_array(ini)).astype(np.uint8)
            keep.append(ini)   # keep f16 canvas10 (not_sep Sub)
            keep.append(helper.make_tensor("canvas10u", U8, list(ini.dims), arr.flatten().tolist()))
        else:
            keep.append(ini)
    keep.append(helper.make_tensor("zerou", U8, [1], [0]))
    g.ClearField("initializer")
    g.initializer.extend(keep)

    u8set = {"c1_up_masked", "c2_up_masked", "c1_down_masked", "c2_down_masked", "out1_sum_1",
             "out1_clip", "out2_sum_1", "out2_clip", "any_color_sum_2", "any_color_clip",
             "bg", "out10"}
    for vi in g.value_info:
        if vi.name in u8set:
            vi.type.tensor_type.elem_type = U8
    g.value_info.append(helper.make_tensor_value_info("belowu", U8, [1, 1, 10, 10]))
    g.value_info.append(helper.make_tensor_value_info("c5u", U8, [1, 1, 10, 10]))
    g.value_info.append(helper.make_tensor_value_info("any_12_u8", U8, [1, 1, 10, 10]))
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
    onnx.save(m, "/tmp/ng/task212_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task212_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task212.json"))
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

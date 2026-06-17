"""task123 u8 value-chain golf — was 4103. Per-channel column lookup: choose color-set P5 vs P4 by a
row/col-sum Max flag, gather the chosen one-hot column, expand to output via a level_map Gather.

LOCKS (stay f16/f32): input_col0=Slice(input) f32 1200B (Slice output, unavoidable); the SELECTOR
chain s40/s04=ReduceSum + flag_P5=Max (no u8 kernel) → bool is_P5 — off the value path.
RECOVERS u8 (all one-hot {0,1}): input_col0_u8=Cast(input_col0→u8) [NEW, gather in u8] → colors_p5/
colors_p4=Gather(input_col0_u8,..) [were f32→f16; DROP the two __h16 casts]; colors_ext=Where(is_P5,
colors_p5,colors_p4); colors_ext_padded=Concat(colors_ext,zero_row_u8); colors_flat=Squeeze; output=
Gather(colors_flat,level_map) (FREE). zero_row→u8 (all-zero); output decl→u8 (scorer thresholds >0).
266/266 expected.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8

DROP = {"colors_p5__h16", "colors_p4__h16"}
U8_VI = {"colors_p5", "colors_p4", "colors_ext", "colors_ext_padded", "colors_flat"}


def build():
    m = onnx.load("work/best/task123.onnx")
    g = m.graph
    new = []
    injected = False
    for nd in g.node:
        out = nd.output[0]
        if out in DROP:                 # drop the f16 casts (Where now reads u8 gathers)
            continue
        if nd.op_type == "Gather" and list(nd.input[:1]) == ["input_col0"]:
            if not injected:            # inject the single u8 cast before the first gather
                new.append(helper.make_node("Cast", ["input_col0"], ["input_col0_u8"], to=U8))
                injected = True
            nd.input[0] = "input_col0_u8"
            new.append(nd)
            continue
        if out == "colors_ext":         # Where(is_P5, p5__h16, p4__h16) -> Where(is_P5, p5, p4)
            nd.input[:] = ["is_P5", "colors_p5", "colors_p4"]
            new.append(nd)
            continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    keep = []
    for ini in g.initializer:
        if ini.name == "zero_row":      # all-zero f16 -> u8
            keep.append(helper.make_tensor("zero_row", U8, list(ini.dims), [0] * 10))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    for vi in g.value_info:
        if vi.name in U8_VI:
            vi.type.tensor_type.elem_type = U8
    g.value_info.append(helper.make_tensor_value_info("input_col0_u8", U8, [1, 10, 30, 1]))
    g.output[0].type.tensor_type.elem_type = U8     # output free; scorer thresholds >0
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
    onnx.save(m, "/tmp/ng/task123_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task123_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task123.json"))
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

"""task10 f32->f16 golf -- was 2940. Per-color value plane V=Einsum(input) -> u8 mask m5 (==color5);
a rank-by-height chain ranks the matching columns; output re-onehot via Equal(palette).

The net is already u8 on the value/mask side (Vh/m5f/rankh/outV u8). The remaining f32 mass is the
RANK/COUNT chain (m5f32/h/hj/cnt/rk/rankj/rankc), all probed <=9 integer -> f16-EXACT. ReduceSum
forces f16 (no u8 ReduceSum). LOCKS: V=Einsum(input) input-coupling f32 (consumed only by Vh=Cast->
u8). RECOVERS f16: flip m5f->m5f32, taller->tallerf, nzc->nzcf casts to=1->10; consts one32/zero32
->f16; the rank chain retyped f16. Boundary in: m5f32=Cast(m5f_u8->f16). Boundary out: rankh=Cast(
rankc_f16->u8) feeds the u8 outV. 268/268 expected. Replica (dtype-only) -> hidden-set safe.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

F16 = TensorProto.FLOAT16
RETYPE_INI = {"zero32", "one32"}
CAST_FLIP = {"m5f32", "tallerf", "nzcf"}             # to=1 (f32) -> to=10 (f16)
F16_VI = {"m5f32", "h", "hj", "tallerf", "cnt", "rk", "nzcf", "rankj", "rankc"}


def build():
    m = onnx.load("work/best/task010.onnx")
    g = m.graph
    keep = []
    for ini in g.initializer:
        if ini.name in RETYPE_INI:
            keep.append(numpy_helper.from_array(numpy_helper.to_array(ini).astype(np.float16), ini.name))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)
    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] in CAST_FLIP:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = F16
    for vi in g.value_info:
        if vi.name in F16_VI:
            vi.type.tensor_type.elem_type = F16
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
    onnx.save(m, "/tmp/ng/task10_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task10_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task010.json"))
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

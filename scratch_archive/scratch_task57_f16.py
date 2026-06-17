"""task57 f32->f16 golf -- was 2936. Bounding-box crop: row/col occupancy -> first-occupied index
via a big-sentinel ReduceMin -> Equal(iota,idx) selection matrices -> Einsum(input,SR,SC) extract.

The index/sentinel chain is f16-exact: big=99 (FINITE -> no f16 inf, so no 0*inf=NaN), all probed
values <=99 integer. ReduceMin forces f16 (no u8 ReduceMin kernel). LOCKS (stay f32): rowsum/colsum
=Einsum(input) input-coupling; SRf/SCf = operands of the final Einsum(input,SRf,SCf) -> dtype must
match the f32 input. RECOVERS f16: consts iota/o32/big/aoff + the index intermediates rhf/ron/rno/
rbg/rmk/r0/r0a (and col twins). Boundary = flip rhf/chf Cast to=1->10 (bool->f16). SR=Equal stays
bool; SRf=Cast(SR->f32) unchanged for the Einsum. 268/268 expected. Replica (dtype-only) -> safe.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

F16 = TensorProto.FLOAT16
RETYPE_INI = {"iota", "o32", "big", "aoff", "boff"}          # f32 consts on the index chain
CAST_FLIP = {"rhf", "chf"}                           # Cast bool->f32 (to=1) -> bool->f16 (to=10)
F16_VI = {"rhf", "ron", "rno", "rbg", "rmk", "r0", "r0a",
          "chf", "con", "cno", "cbg", "cmk", "c0", "c0b"}


def build():
    m = onnx.load("work/best/task057.onnx")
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
    onnx.save(m, "/tmp/ng/task57_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task57_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task057.json"))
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

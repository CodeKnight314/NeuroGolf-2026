"""task7 u8 value-chain golf (was 3368).

V = Einsum(input,ar10,EN,EN) f32 (input-coupling, locked). Everything downstream is the value
plane: Vh=Cast(V) -> 3x [Mul(Vh,Ck)->ReduceMax->Mul(.,Ck)] -> Add chain -> +1 -> Pad -> Equal.
Ck are {0,1} region masks; range-probe: every f16 tensor is a non-neg int in [0,10] -> no
overflow, NO Sub -> no underflow. u8 Mul/Add/ReduceMax/Pad/Equal all OK @opset14.

Cast(V f32 -> u8) exact (0..9). Consts C0/C1/C2 {0,1} -> u8, one16 -> u8 1, palp1[1..10] -> u8.
ar10/EN stay f32. Pure dtype golf -> hidden-correct. est ~1975 (+0.53).
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8
U8_TENSORS = {"Vh", "p0", "pv0", "t0", "p1", "pv1", "t1", "p2", "pv2", "t2",
              "s01", "outV", "Vp1", "padded"}


def build():
    m = onnx.load("work/best/task007.onnx")
    g = m.graph
    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] == "Vh":
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
    keep = []
    for ini in g.initializer:
        if ini.name in ("C0", "C1", "C2"):
            from onnx import numpy_helper as nh
            arr = nh.to_array(ini).astype(np.uint8)
            keep.append(helper.make_tensor(ini.name, U8, list(arr.shape), arr.flatten().tolist()))
        elif ini.name == "one16":
            keep.append(helper.make_tensor("one16", U8, [], [1]))
        elif ini.name == "palp1":
            keep.append(helper.make_tensor("palp1", U8, [1, 10, 1, 1], list(range(1, 11))))
        else:
            keep.append(ini)  # ar10/EN stay f32; pad30 i64
    g.ClearField("initializer")
    g.initializer.extend(keep)
    for vi in g.value_info:
        if vi.name in U8_TENSORS:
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
    onnx.save(m, "/tmp/ng/task007_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task007_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task007.json"))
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

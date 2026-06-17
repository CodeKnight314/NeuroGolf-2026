# task114 surgical fold: store the Gather index table as [4,1,25] instead of [4,25]
# so Gather emits [1,1,25] directly into GatherElements, eliminating the Reshape node,
# the ng_shape1125 const (3 params), and the ng_gidx[1,25] i32 intermediate (100B mem).
# Byte-identical function (same index values, just one fewer reshape). 868 -> ~765.
import os, sys, json
import numpy as np
import onnx
from onnx import numpy_helper as nh, TensorProto

SRC = "work/best/task114.onnx"
OUT = "/tmp/ng/task114_idxfold.onnx"


def build():
    m = onnx.load(SRC)
    g = m.graph

    # 1) reshape the index table initializer [4,25] -> [4,1,25] (same 100 values)
    tbl = next(it for it in g.initializer if it.name == "ng_idxtable")
    arr = nh.to_array(tbl)
    assert arr.shape == (4, 25), arr.shape
    arr3 = arr.reshape(4, 1, 25)
    tbl.CopyFrom(nh.from_array(arr3, name="ng_idxtable"))

    # 2) locate the reshape that produced the GatherElements index, and the Gather feeding it
    resh = next(nd for nd in g.node
                if nd.op_type == "Reshape" and nd.output[0] == "Where_2_output")
    gidx_name = resh.input[0]              # 'ng_gidx' (the Gather output)
    shape_init = resh.input[1]             # 'ng_shape1125'
    gath = next(nd for nd in g.node
                if nd.op_type == "Gather" and nd.output[0] == gidx_name)
    assert gath.input[0] == "ng_idxtable"

    # 3) rewire GatherElements to read the Gather output directly, drop the Reshape
    ge = next(nd for nd in g.node if nd.op_type == "GatherElements")
    ge.input[0] = ge.input[0]              # data (Concat) unchanged
    ge.input[1] = gidx_name                # index: Where_2_output -> ng_gidx
    g.node.remove(resh)

    # 4) drop the now-unused shape initializer (3 params)
    sh = next((it for it in g.initializer if it.name == shape_init), None)
    if sh is not None:
        g.initializer.remove(sh)

    # 5) fix value_info: ng_gidx is now [1,1,25] i32; Where_2_output no longer exists
    keep = []
    for vi in g.value_info:
        if vi.name == "Where_2_output":
            continue
        if vi.name == gidx_name:
            vi.CopyFrom(onnx.helper.make_tensor_value_info(gidx_name, TensorProto.INT32, [1, 1, 25]))
        keep.append(vi)
    del g.value_info[:]
    g.value_info.extend(keep)

    onnx.checker.check_model(m)
    return m


def onehot(grid):
    a = np.asarray(grid); H, W = a.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(min(H, 30)):
        for c in range(min(W, 30)):
            x[0, a[r, c], r, c] = 1.0
    return x


def main():
    m = build()
    os.makedirs("/tmp/ng", exist_ok=True)
    onnx.save(m, OUT)
    import onnxruntime as ort
    sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task114.json"))
    exs = t["train"] + t["test"] + t.get("arc-gen", [])
    bad = ev = 0
    for k, ex in enumerate(exs):
        gi = np.asarray(ex["input"]); go = np.asarray(ex["output"])
        if max(gi.shape) > 30 or max(go.shape) > 30:
            continue
        ev += 1
        y = sess.run(None, {"input": onehot(gi)})[0]
        if not np.array_equal(y > 0, onehot(go) > 0):
            bad += 1
            if bad <= 3:
                print("MISMATCH ex", k, gi.shape, "->", go.shape)
    print(f"onnxruntime exact: {ev - bad}/{ev} ({len(exs)} total)")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory") if k in r})


if __name__ == "__main__":
    main()

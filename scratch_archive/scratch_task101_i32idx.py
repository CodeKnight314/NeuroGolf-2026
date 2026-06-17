# task101 int64->int32 Gather indices: all 23 Gather index tensors are produced by Cast(to=7).
# Gather accepts int32 indices and returns identical results, so flipping to=6 halves each
# index tensor (8B->4B/elem). Function byte-identical -> hidden-safe even on WALL.
import os, sys, json
import numpy as np
import onnx
from onnx import TensorProto as T

SRC = "work/best/task101.onnx"
OUT = "/tmp/ng/task101_i32idx.onnx"


def build():
    m = onnx.load(SRC); g = m.graph
    prod = {o: nd for nd in g.node for o in nd.output}
    # index tensors = input[1] of every Gather
    gather_idx = set()
    for nd in g.node:
        if nd.op_type == "Gather" and len(nd.input) > 1:
            gather_idx.add(nd.input[1])
    # flip the Cast(to=7) that produces each gather index -> to=6 (int32)
    flipped = set()
    for idx in gather_idx:
        pnd = prod.get(idx)
        if pnd is None or pnd.op_type != "Cast":
            continue
        toattr = next(a for a in pnd.attribute if a.name == "to")
        if toattr.i != 7:
            continue
        toattr.i = 6   # INT32
        flipped.add(idx)
    # demote value_info dtype for the flipped tensors
    n = 0
    for vi in g.value_info:
        if vi.name in flipped:
            vi.type.tensor_type.elem_type = T.INT32
            n += 1
    print(f"flipped {len(flipped)} Cast(to=7)->int32, updated {n} value_info")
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
    t = json.load(open("neurogolf-2026/task101.json"))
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

"""task375: solid grid with one 0 hole; both diagonals through the hole become
0 (X pattern). out = Where(|r-hr|==|c-hc| & in-grid, ch0, input).
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

nodes, inits, vinfo = [], [], []
cnt = 0


def ini(arr, dtype=np.float32, name=None):
    global cnt
    nm = name or f"i{cnt}"
    cnt += 1
    inits.append(onnx.numpy_helper.from_array(np.asarray(arr, dtype), nm))
    return nm


def n(op, ins, shape, tp=TP.FLOAT, out=None, **attrs):
    global cnt
    nm = out or f"t{cnt}"
    cnt += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


ax13 = ini([1, 3], np.int64); ax12 = ini([1, 2], np.int64)
half = ini([0.5])
w0r = np.zeros((1, 10, 1, 30), np.float32); w0r[0, 0] = 1
W0r = ini(w0r)
w0c = np.zeros((1, 10, 30, 1), np.float32); w0c[0, 0] = 1
W0c = ini(w0c)
iotar = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1))
iotac = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30))
ch0c = np.zeros((1, 10, 1, 1), np.float32); ch0c[0, 0] = 1
ch0i = ini(ch0c)

h0r = n("Conv", ["input", W0r], (1, 1, 30, 1))
h0c = n("Conv", ["input", W0c], (1, 1, 1, 30))
hr = n("ArgMax", [h0r], (1, 1, 1, 1), TP.INT64, axis=2, keepdims=1)
hc = n("ArgMax", [h0c], (1, 1, 1, 1), TP.INT64, axis=3, keepdims=1)
hrf = n("Cast", [hr], (1, 1, 1, 1), to=TP.FLOAT)
hcf = n("Cast", [hc], (1, 1, 1, 1), to=TP.FLOAT)
da = n("Sub", [iotar, hrf], (1, 1, 30, 1))
db = n("Sub", [iotac, hcf], (1, 1, 1, 30))
aa = n("Abs", [da], (1, 1, 30, 1))
ab = n("Abs", [db], (1, 1, 1, 30))
eq = n("Equal", [aa, ab], (1, 1, 30, 30), TP.BOOL)
rsum = n("ReduceSum", ["input", ax13], (1, 1, 30, 1))
csum = n("ReduceSum", ["input", ax12], (1, 1, 1, 30))
inr = n("Greater", [rsum, half], (1, 1, 30, 1), TP.BOOL)
inc = n("Greater", [csum, half], (1, 1, 1, 30), TP.BOOL)
a1 = n("And", [eq, inr], (1, 1, 30, 30), TP.BOOL)
mask = n("And", [a1, inc], (1, 1, 30, 30), TP.BOOL)
n("Where", [mask, ch0i, "input"], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task375",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task375_xhole.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task375_xhole.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task375.json"))
    bad = tot = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task375_xhole.onnx"), t, run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

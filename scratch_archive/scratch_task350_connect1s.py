"""task350: scattered 1s; every pair of 1s aligned in a row/col is connected
with 8s (exclusive of the 1s). Verified 267/267. Grids up to 26x24.

between-test via prefix counts, not running-max MaxPool pairs: a 0-cell is
between two row-aligned 1s iff 1 <= rowprefix(c) < rowtotal. Prefix sums =
triangular f16 MatMuls; totals = 1-D reduces. Union of both orientations,
minus the 1s; bool-Pad; free Where(mask, 8-onehot, input).
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
I64 = TP.INT64
BOOL = TP.BOOL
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


R, C = 26, 24
s1c = ini([1, 0, 0], np.int64); e1c = ini([2, R, C], np.int64)
ax123 = ini([1, 2, 3], np.int64)
chalf = ini([0.5], np.float16)
UC = ini(np.triu(np.ones((C, C), np.float16)), np.float16)
LR_ = ini(np.tril(np.ones((R, R), np.float16)), np.float16)
oh8 = ini(np.eye(10, dtype=np.float32)[8].reshape(1, 10, 1, 1))
padsb = ini([0, 0, 0, 0, 0, 0, 30 - R, 30 - C], np.int64)

m1 = n("Slice", ["input", s1c, e1c, ax123], (1, 1, R, C))
m1h = n("Cast", [m1], (1, 1, R, C), F16, to=F16)
m1b = n("Greater", [m1h, chalf], (1, 1, R, C), BOOL)
lc = n("MatMul", [m1h, UC], (1, 1, R, C), F16)
rt = n("ReduceSum", [m1h, ini([3], np.int64)], (1, 1, R, 1), F16,
       keepdims=1)
ge1h = n("GreaterOrEqual", [lc, chalf], (1, 1, R, C), BOOL)
lth = n("Less", [lc, rt], (1, 1, R, C), BOOL)
bh = n("And", [ge1h, lth], (1, 1, R, C), BOOL)
vc = n("MatMul", [LR_, m1h], (1, 1, R, C), F16)
ct = n("ReduceSum", [m1h, ini([2], np.int64)], (1, 1, 1, C), F16,
       keepdims=1)
ge1v = n("GreaterOrEqual", [vc, chalf], (1, 1, R, C), BOOL)
ltv = n("Less", [vc, ct], (1, 1, R, C), BOOL)
bv = n("And", [ge1v, ltv], (1, 1, R, C), BOOL)
un = n("Or", [bh, bv], (1, 1, R, C), BOOL)
nm1 = n("Not", [m1b], (1, 1, R, C), BOOL)
mask = n("And", [un, nm1], (1, 1, R, C), BOOL)
m30 = n("Pad", [mask, padsb], (1, 1, 30, 30), BOOL)
n("Where", [m30, oh8, "input"], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task350",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task350_connect1s.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task350_connect1s.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task350.json"))
    bad = tot_ = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            tot_ += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot_-bad}/{tot_}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task350_connect1s.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

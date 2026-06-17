"""task064: rectangle + dots; dots aligned with the rect's row/col span get
connected to it by a segment of dot color.

Construction: per-channel bboxes from free ReduceSum profiles + ArgMax identify
the rect channel (bbox area == count, h,w >= 2) and dot channel (present, not
rect, not bg). A-plane (non-bg) via 1x1 Conv with computed weights; per-line
spans via ArgMax first/last + iota compares; gates = rect bbox scalars; final
Where(fill, dot1h, input) writes "output" for free.
"""
import json
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

nodes, inits, vinfo = [], [], []
cnt = 0


def ini(arr, dtype=np.float32, name=None):
    global cnt
    nm = name or f"i{cnt}"
    cnt += 1
    a = np.asarray(arr, dtype)
    inits.append(onnx.numpy_helper.from_array(a, nm))
    return nm


def n(op, ins, shape, tp=TP.FLOAT, out=None, **attrs):
    global cnt
    nm = out or f"t{cnt}"
    cnt += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


ax1 = ini([1], np.int64)
ax2 = ini([2], np.int64)
ax3 = ini([3], np.int64)
one_f = ini([1.0])
half = ini([0.5])
zero_f = ini([0.0])
zero_i = ini([0], np.int64)
one_i = ini([1], np.int64)
iw = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30))
ih = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1))

rowcnt = n("ReduceSum", ["input", ax3], (1, 10, 30, 1))
colcnt = n("ReduceSum", ["input", ax2], (1, 10, 1, 30))
counts = n("ReduceSum", [rowcnt, ax2], (1, 10, 1, 1))

clipR = n("Min", [rowcnt, one_f], (1, 10, 30, 1))
clipC = n("Min", [colcnt, one_f], (1, 10, 1, 30))
fR = n("ArgMax", [clipR], (1, 10, 1, 1), TP.INT64, axis=2, keepdims=1)
lR = n("ArgMax", [clipR], (1, 10, 1, 1), TP.INT64, axis=2, keepdims=1, select_last_index=1)
fC = n("ArgMax", [clipC], (1, 10, 1, 1), TP.INT64, axis=3, keepdims=1)
lC = n("ArgMax", [clipC], (1, 10, 1, 1), TP.INT64, axis=3, keepdims=1, select_last_index=1)
h = n("Sub", [lR, fR], (1, 10, 1, 1), TP.INT64)
w = n("Sub", [lC, fC], (1, 10, 1, 1), TP.INT64)
h1 = n("Add", [h, one_i], (1, 10, 1, 1), TP.INT64)
w1 = n("Add", [w, one_i], (1, 10, 1, 1), TP.INT64)
area = n("Mul", [h1, w1], (1, 10, 1, 1), TP.INT64)
areaf = n("Cast", [area], (1, 10, 1, 1), to=TP.FLOAT)
okarea = n("Equal", [areaf, counts], (1, 10, 1, 1), TP.BOOL)
h2 = n("Greater", [h, zero_i], (1, 10, 1, 1), TP.BOOL)
w2 = n("Greater", [w, zero_i], (1, 10, 1, 1), TP.BOOL)
present = n("Greater", [counts, half], (1, 10, 1, 1), TP.BOOL)
a1 = n("And", [okarea, h2], (1, 10, 1, 1), TP.BOOL)
a2 = n("And", [w2, present], (1, 10, 1, 1), TP.BOOL)
isrect = n("And", [a1, a2], (1, 10, 1, 1), TP.BOOL)
bgmax = n("ReduceMax", [counts], (1, 1, 1, 1), axes=[1], keepdims=1)
bg1h = n("Equal", [counts, bgmax], (1, 10, 1, 1), TP.BOOL)
rb = n("Or", [isrect, bg1h], (1, 10, 1, 1), TP.BOOL)
nrb = n("Not", [rb], (1, 10, 1, 1), TP.BOOL)
isdot = n("And", [present, nrb], (1, 10, 1, 1), TP.BOOL)
dot_f = n("Cast", [isdot], (1, 10, 1, 1), to=TP.FLOAT)
rect_f = n("Cast", [isrect], (1, 10, 1, 1), to=TP.FLOAT)
nbg = n("Not", [bg1h], (1, 10, 1, 1), TP.BOOL)
WA = n("Cast", [nbg], (1, 10, 1, 1), to=TP.FLOAT)

A = n("Conv", ["input", WA], (1, 1, 30, 30))

fA = n("ArgMax", [A], (1, 1, 30, 1), TP.INT64, axis=3, keepdims=1)
lA = n("ArgMax", [A], (1, 1, 30, 1), TP.INT64, axis=3, keepdims=1, select_last_index=1)
fAf = n("Cast", [fA], (1, 1, 30, 1), to=TP.FLOAT)
lAf = n("Cast", [lA], (1, 1, 30, 1), to=TP.FLOAT)
geH = n("GreaterOrEqual", [iw, fAf], (1, 1, 30, 30), TP.BOOL)
leH = n("LessOrEqual", [iw, lAf], (1, 1, 30, 30), TP.BOOL)
spanH = n("And", [geH, leH], (1, 1, 30, 30), TP.BOOL)

fAv = n("ArgMax", [A], (1, 1, 1, 30), TP.INT64, axis=2, keepdims=1)
lAv = n("ArgMax", [A], (1, 1, 1, 30), TP.INT64, axis=2, keepdims=1, select_last_index=1)
fAvf = n("Cast", [fAv], (1, 1, 1, 30), to=TP.FLOAT)
lAvf = n("Cast", [lAv], (1, 1, 1, 30), to=TP.FLOAT)
geV = n("GreaterOrEqual", [ih, fAvf], (1, 1, 30, 30), TP.BOOL)
leV = n("LessOrEqual", [ih, lAvf], (1, 1, 30, 30), TP.BOOL)
spanV = n("And", [geV, leV], (1, 1, 30, 30), TP.BOOL)

scal = {}
for nm, src in (("rR0", fR), ("rR1", lR), ("rC0", fC), ("rC1", lC)):
    cf = n("Cast", [src], (1, 10, 1, 1), to=TP.FLOAT)
    m = n("Mul", [cf, rect_f], (1, 10, 1, 1))
    scal[nm] = n("ReduceSum", [m, ax1], (1, 1, 1, 1))
gr0 = n("GreaterOrEqual", [ih, scal["rR0"]], (1, 1, 30, 1), TP.BOOL)
gr1 = n("LessOrEqual", [ih, scal["rR1"]], (1, 1, 30, 1), TP.BOOL)
gateRow = n("And", [gr0, gr1], (1, 1, 30, 1), TP.BOOL)
gc0 = n("GreaterOrEqual", [iw, scal["rC0"]], (1, 1, 1, 30), TP.BOOL)
gc1 = n("LessOrEqual", [iw, scal["rC1"]], (1, 1, 1, 30), TP.BOOL)
gateCol = n("And", [gc0, gc1], (1, 1, 1, 30), TP.BOOL)

fH = n("And", [spanH, gateRow], (1, 1, 30, 30), TP.BOOL)
fV = n("And", [spanV, gateCol], (1, 1, 30, 30), TP.BOOL)
fHV = n("Or", [fH, fV], (1, 1, 30, 30), TP.BOOL)
notA = n("Equal", [A, zero_f], (1, 1, 30, 30), TP.BOOL)
fill = n("And", [fHV, notA], (1, 1, 30, 30), TP.BOOL)
n("Where", [fill, dot_f, "input"], (1, 10, 30, 30), TP.FLOAT, out="output")

graph = H.make_graph(
    nodes, "task064",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task064_connect.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for c in range(10):
        x[0, c, :Hh, :Ww] = (gg == c)
    return x


def main():
    import onnxruntime as ort
    import sys
    sess = ort.InferenceSession("/tmp/ng/task064_connect.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task064.json"))
    bad = 0
    tot = 0
    for s in ("train", "test", "arc-gen"):
        for k, ex in enumerate(t.get(s, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            want = onehot(ex["output"])
            if not (out == want).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, k)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    m = onnx.load("/tmp/ng/task064_connect.onnx")
    task = json.load(open("neurogolf-2026/task064.json"))
    r = scorer.evaluate(m, task, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

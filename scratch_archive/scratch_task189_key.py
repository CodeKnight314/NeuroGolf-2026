"""task189: 9x9 split by an 8-wall cross (row/col at 2 or 6); 2x2 corner key,
6x6 template of 3s diagonal-opposite. Output 6x6 = template with each 3 ->
key color of its 3x3 quadrant. Verified 266/266 in numpy.

Wall located by ArgMax on ch8 row/col counts; key cells read as one-hot
(1,10,1,1) vectors via MatMul column selections; color field = nested Where
over STATIC 3-half masks; template sampled by GridSample at computed origin;
final Where(mask3, cf, ch0) + Pad -> f16 output.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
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


ax3 = ini([3], np.int64); ax2 = ini([2], np.int64)
s8r = ini([8], np.int64); e8r = ini([9], np.int64); ax1i = ini([1], np.int64)
fourf = ini([4.0]); zerof = ini([0.0]); threef = ini([3.0]); sevenf = ini([7.0])
onef = ini([1.0])
iota30r = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1))
iota6r = ini(np.arange(6, dtype=np.float32).reshape(1, 6, 1, 1))
iota6c = ini(np.arange(6, dtype=np.float32).reshape(1, 1, 6, 1))
q3r = ini((np.arange(6) < 3).reshape(1, 1, 6, 1), bool)
q3c = ini((np.arange(6) < 3).reshape(1, 1, 1, 6), bool)
zc6 = ini(np.zeros((1, 1, 6, 1), np.float32))
zr6 = ini(np.zeros((1, 6, 1, 1), np.float32))
c145 = ini([14.5]); inv145 = ini([1.0 / 14.5]); half = ini([0.5])
ch0c = np.zeros((1, 10, 1, 1), np.float16); ch0c[0, 0] = 1
ch0i = ini(ch0c, np.float16)
s3i = ini([3, 0, 0], np.int64); e3i = ini([4, 6, 6], np.int64); ax123 = ini([1, 2, 3], np.int64)
padsP = ini([0, 0, 0, 0, 0, 0, 24, 24], np.int64)

rowcnt = n("ReduceSum", ["input", ax3], (1, 10, 30, 1))
colcnt = n("ReduceSum", ["input", ax2], (1, 10, 1, 30))
r8 = n("Slice", [rowcnt, s8r, e8r, ax1i], (1, 1, 30, 1))
c8 = n("Slice", [colcnt, s8r, e8r, ax1i], (1, 1, 1, 30))
wr = n("ArgMax", [r8], (1, 1, 1, 1), TP.INT64, axis=2, keepdims=1)
wc = n("ArgMax", [c8], (1, 1, 1, 1), TP.INT64, axis=3, keepdims=1)
wrf = n("Cast", [wr], (1, 1, 1, 1), to=TP.FLOAT)
wcf = n("Cast", [wc], (1, 1, 1, 1), to=TP.FLOAT)
rtop = n("Less", [wrf, fourf], (1, 1, 1, 1), TP.BOOL)
cleft = n("Less", [wcf, fourf], (1, 1, 1, 1), TP.BOOL)
kr0 = n("Where", [rtop, zerof, sevenf], (1, 1, 1, 1))
kc0 = n("Where", [cleft, zerof, sevenf], (1, 1, 1, 1))
tr0 = n("Where", [rtop, threef, zerof], (1, 1, 1, 1))
tc0 = n("Where", [cleft, threef, zerof], (1, 1, 1, 1))

kr1 = n("Add", [kr0, onef], (1, 1, 1, 1))
kc1 = n("Add", [kc0, onef], (1, 1, 1, 1))
cs0 = n("Equal", [iota30r, kc0], (1, 1, 30, 1), TP.BOOL)
cs0f = n("Cast", [cs0], (1, 1, 30, 1), to=TP.FLOAT)
cs1 = n("Equal", [iota30r, kc1], (1, 1, 30, 1), TP.BOOL)
cs1f = n("Cast", [cs1], (1, 1, 30, 1), to=TP.FLOAT)
rs0 = n("Equal", [iota30r, kr0], (1, 1, 30, 1), TP.BOOL)
rs0f = n("Cast", [rs0], (1, 1, 30, 1), to=TP.FLOAT)
rs0T = n("Transpose", [rs0f], (1, 1, 1, 30), perm=[0, 1, 3, 2])
rs1 = n("Equal", [iota30r, kr1], (1, 1, 30, 1), TP.BOOL)
rs1f = n("Cast", [rs1], (1, 1, 30, 1), to=TP.FLOAT)
rs1T = n("Transpose", [rs1f], (1, 1, 1, 30), perm=[0, 1, 3, 2])

col0 = n("MatMul", ["input", cs0f], (1, 10, 30, 1))
col1 = n("MatMul", ["input", cs1f], (1, 10, 30, 1))
K00 = n("MatMul", [rs0T, col0], (1, 10, 1, 1))
K01 = n("MatMul", [rs0T, col1], (1, 10, 1, 1))
K10 = n("MatMul", [rs1T, col0], (1, 10, 1, 1))
K11 = n("MatMul", [rs1T, col1], (1, 10, 1, 1))
K00h = n("Cast", [K00], (1, 10, 1, 1), F16, to=F16)
K01h = n("Cast", [K01], (1, 10, 1, 1), F16, to=F16)
K10h = n("Cast", [K10], (1, 10, 1, 1), F16, to=F16)
K11h = n("Cast", [K11], (1, 10, 1, 1), F16, to=F16)

leftf = n("Where", [q3r, K00h, K10h], (1, 10, 6, 1), F16)
rightf = n("Where", [q3r, K01h, K11h], (1, 10, 6, 1), F16)
cf = n("Where", [q3c, leftf, rightf], (1, 10, 6, 6), F16)

xs = n("Add", [iota6c, tc0], (1, 1, 6, 1))
xn0 = n("Sub", [xs, c145], (1, 1, 6, 1))
xn = n("Mul", [xn0, inv145], (1, 1, 6, 1))
ys = n("Add", [iota6r, tr0], (1, 6, 1, 1))
yn0 = n("Sub", [ys, c145], (1, 6, 1, 1))
yn = n("Mul", [yn0, inv145], (1, 6, 1, 1))
xpart = n("Concat", [xn, zc6], (1, 1, 6, 2), axis=3)
ypart = n("Concat", [zr6, yn], (1, 6, 1, 2), axis=3)
grid = n("Add", [xpart, ypart], (1, 6, 6, 2))
gs = n("GridSample", ["input", grid], (1, 10, 6, 6),
       mode="nearest", padding_mode="zeros", align_corners=1)
m3 = n("Slice", [gs, s3i, e3i, ax123], (1, 1, 6, 6))
m3b = n("Greater", [m3, half], (1, 1, 6, 6), TP.BOOL)
out6 = n("Where", [m3b, cf, ch0i], (1, 10, 6, 6), F16)
n("Pad", [out6, padsP], (1, 10, 30, 30), F16, out="output")

graph = H.make_graph(
    nodes, "task189",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", F16, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 16)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task189_key.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task189_key.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task189.json"))
    bad = tot = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task189_key.onnx"), t, run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

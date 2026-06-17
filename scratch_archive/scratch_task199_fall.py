"""task199: single marker C at (r0,c0) on NxN; output: C falls to (r0+1,c0),
rows 0..r0 get 4-lines at columns with (c-c0) even. Verified 266/266 numpy
(always square, marker never on the bottom row).

Rank-5 MatMul v-plane (findings trick): V = A(30,5) @ B(5,30) with
A = [r<=r0, r==r0+1, 100*[r>=N], ones, ones] (computed/const rows),
B = [4*[(c-c0)%2==0][c<N], C*[c==c0], ones, 100*[c>=N], 0] cols;
Equal(V, palette) bool output free. Reads via two vals-kernel Convs+ArgMax.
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


ax123 = ini([1, 2, 3], np.int64)
wr = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1) * np.ones((1, 1, 1, 30), np.float32)
Wcol = ini(wr.reshape(1, 10, 1, 30))  # row profile (sums over cols)
Wrow = ini(wr.reshape(1, 10, 30, 1))  # col profile (sums over rows)
riota = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 30, 1), np.float16)
ciota = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30), np.float16)
ones30r = ini(np.ones((1, 1, 30, 1), np.float16), np.float16)
c1h = ini([1.0], np.float16); c2h = ini([2.0], np.float16)
chalf = ini([0.5], np.float16)
c4h = ini([4.0], np.float16); c100h = ini([100.0], np.float16)
zeroh = ini(np.array(0, np.float16).reshape(1, 1, 1, 1), np.float16)
ones30c100 = ini(100 * np.ones((1, 1, 1, 30), np.float16), np.float16)
zeros30c = ini(np.zeros((1, 1, 1, 30), np.float16), np.float16)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

# reads: r0/c0/C/N
rp = n("Conv", ["input", Wcol], (1, 1, 30, 1))   # value per row
cp = n("Conv", ["input", Wrow], (1, 1, 1, 30))   # value per col
rph = n("Cast", [rp], (1, 1, 30, 1), F16, to=F16)
cph = n("Cast", [cp], (1, 1, 1, 30), F16, to=F16)
r0 = n("ArgMax", [rph], (1, 1, 1, 1), I64, axis=2, keepdims=1)
c0 = n("ArgMax", [cph], (1, 1, 1, 1), I64, axis=3, keepdims=1)
C = n("ReduceMax", [rph], (1, 1, 1, 1), F16, axes=[2, 3], keepdims=1)
r0h = n("Cast", [r0], (1, 1, 1, 1), F16, to=F16)
c0h = n("Cast", [c0], (1, 1, 1, 1), F16, to=F16)
tot = n("ReduceSum", ["input", ax123], (1, 1, 1, 1), keepdims=1)
Nf = n("Sqrt", [tot], (1, 1, 1, 1))
Nh = n("Cast", [Nf], (1, 1, 1, 1), F16, to=F16)

# A rows
a1b = n("LessOrEqual", [riota, r0h], (1, 1, 30, 1), BOOL)
a1 = n("Cast", [a1b], (1, 1, 30, 1), F16, to=F16)
r1h = n("Add", [r0h, c1h], (1, 1, 1, 1), F16)
a2b = n("Equal", [riota, r1h], (1, 1, 30, 1), BOOL)
a2 = n("Cast", [a2b], (1, 1, 30, 1), F16, to=F16)
a3b = n("GreaterOrEqual", [riota, Nh], (1, 1, 30, 1), BOOL)
a3f = n("Cast", [a3b], (1, 1, 30, 1), F16, to=F16)
a3 = n("Mul", [a3f, c100h], (1, 1, 30, 1), F16)
A = n("Concat", [a1, a2, a3, ones30r], (1, 1, 30, 4), F16, axis=3)

# B cols
e = n("Sub", [ciota, c0h], (1, 1, 1, 30), F16)
q = n("Div", [e, c2h], (1, 1, 1, 30), F16)
f = n("Floor", [q], (1, 1, 1, 30), F16)
f2 = n("Mul", [f, c2h], (1, 1, 1, 30), F16)
m2 = n("Sub", [e, f2], (1, 1, 1, 30), F16)
pb = n("Equal", [m2, zeroh], (1, 1, 1, 30), BOOL)
clt = n("Less", [ciota, Nh], (1, 1, 1, 30), BOOL)
pbc = n("And", [pb, clt], (1, 1, 1, 30), BOOL)
pf = n("Cast", [pbc], (1, 1, 1, 30), F16, to=F16)
b1 = n("Mul", [pf, c4h], (1, 1, 1, 30), F16)
eqc = n("Equal", [ciota, c0h], (1, 1, 1, 30), BOOL)
eqf = n("Cast", [eqc], (1, 1, 1, 30), F16, to=F16)
b2 = n("Mul", [eqf, C], (1, 1, 1, 30), F16)
cgeb = n("GreaterOrEqual", [ciota, Nh], (1, 1, 1, 30), BOOL)
cgef = n("Cast", [cgeb], (1, 1, 1, 30), F16, to=F16)
b4 = n("Mul", [cgef, c100h], (1, 1, 1, 30), F16)
b3 = ones30c100
B = n("Concat", [b1, b2, b3, b4], (1, 1, 4, 30), F16, axis=2)

V = n("MatMul", [A, B], (1, 1, 30, 30), F16)
n("Equal", [V, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task199",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task199_fall.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task199_fall.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task199.json"))
    bad = tot_ = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot_ += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot_-bad}/{tot_}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task199_fall.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

"""task189: 9x9 grid; 8-lines (row+col at index 2 or 6) fence off a 2x2
color key in one corner; the opposite 6x6 region holds a pattern of 3s.
Output 6x6 = pattern with each 3 recolored by its quadrant's key color.
Verified 266/266 numpy.

No value Conv: key colors read as 4 dynamic 3-axis Slices (1,10,1,1) off
input, dotted with chiota. Line positions via ArgMax of ch8 row/col sums;
offsets pr0 = 3*[r8==2], kr0 = 7*[r8==6]. Pattern crop = double Gather of
the ch3 mask. Quadrant plane assembled from broadcast halves; V = mask3 *
Q; Equal palette at 6x6; bool-Pad free output.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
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
ax23 = ini([2, 3], np.int64)
ax1i = ini([1], np.int64)
s8 = ini([8, 0, 0], np.int64); e8 = ini([9, 9, 9], np.int64)
s3 = ini([3, 0, 0], np.int64); e3 = ini([4, 9, 9], np.int64)
chiota = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
i6 = ini(np.arange(6, dtype=np.float16).reshape(1, 1, 6, 1), np.float16)
ci6 = ini(np.arange(6, dtype=np.float16).reshape(1, 1, 1, 6), np.float16)
c3h = ini([3.0], np.float16)
c7h = ini([7.0], np.float16)
oneh = ini([1.0], np.float16)
sh6 = ini([6], np.int64)
sh1 = ini([1], np.int64)
ten11 = ini([10, 1, 1], np.int64)
padsb = ini([0, 0, 0, 0, 0, 0, 24, 24], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

M8 = n("Slice", ["input", s8, e8, ax123], (1, 1, 9, 9))
r8p = n("ReduceSum", [M8, ini([3], np.int64)], (1, 1, 9, 1), keepdims=1)
c8p = n("ReduceSum", [M8, ini([2], np.int64)], (1, 1, 1, 9), keepdims=1)
r8 = n("ArgMax", [r8p], (1, 1, 1, 1), I64, axis=2, keepdims=1)
c8 = n("ArgMax", [c8p], (1, 1, 1, 1), I64, axis=3, keepdims=1)
r8h = n("Cast", [r8], (1, 1, 1, 1), F16, to=F16)
c8h = n("Cast", [c8], (1, 1, 1, 1), F16, to=F16)


def offsets(lineh):
    # line at 2 -> pattern offset 3, key offset 0; line at 6 -> 0 / 7
    is2 = n("Less", [lineh, c3h], (1, 1, 1, 1), BOOL)
    f2 = n("Cast", [is2], (1, 1, 1, 1), F16, to=F16)
    p0 = n("Mul", [f2, c3h], (1, 1, 1, 1), F16)
    k0 = n("Mul", [n("Sub", [oneh, f2], (1, 1, 1, 1), F16), c7h],
           (1, 1, 1, 1), F16)
    k0i = n("Reshape", [n("Cast", [k0], (1, 1, 1, 1), I64, to=I64), sh1],
            (1,), I64)
    return p0, k0i


pr0, kr0 = offsets(r8h)
pc0, kc0 = offsets(c8h)

# pattern crop (ch3 mask)
M3 = n("Slice", ["input", s3, e3, ax123], (1, 1, 9, 9))
M3h = n("Cast", [M3], (1, 1, 9, 9), F16, to=F16)


def gidx(base):
    a = n("Add", [i6, base], (1, 1, 6, 1), F16)
    ii = n("Cast", [a], (1, 1, 6, 1), I64, to=I64)
    return n("Reshape", [ii, sh6], (6,), I64)


G1 = n("Gather", [M3h, gidx(pr0)], (1, 1, 6, 9), F16, axis=2)
P6 = n("Gather", [G1, gidx(pc0)], (1, 1, 6, 6), F16, axis=3)

# key color scalars via dynamic slices
zero1 = ini([0], np.int64)
one1 = ini([1], np.int64)


def keyval(dr, dc):
    rr = n("Add", [kr0, zero1 if dr == 0 else one1], (1,), I64)
    cc = n("Add", [kc0, zero1 if dc == 0 else one1], (1,), I64)
    st = n("Concat", [zero1, rr, cc], (3,), I64, axis=0)
    en = n("Add", [st, ten11], (3,), I64)
    sl = n("Slice", ["input", st, en, ax123], (1, 10, 1, 1))
    mm = n("Mul", [sl, chiota], (1, 10, 1, 1))
    sv = n("ReduceSum", [mm, ax1i], (1, 1, 1, 1), keepdims=1)
    return n("Cast", [sv], (1, 1, 1, 1), F16, to=F16)


kTL = keyval(0, 0); kTR = keyval(0, 1)
kBL = keyval(1, 0); kBR = keyval(1, 1)

qrb = n("Less", [i6, c3h], (1, 1, 6, 1), BOOL)
qr = n("Cast", [qrb], (1, 1, 6, 1), F16, to=F16)
qcb = n("Less", [ci6, c3h], (1, 1, 1, 6), BOOL)
qc = n("Cast", [qcb], (1, 1, 1, 6), F16, to=F16)
dT = n("Sub", [kTL, kTR], (1, 1, 1, 1), F16)
Qt = n("Add", [n("Mul", [qc, dT], (1, 1, 1, 6), F16), kTR], (1, 1, 1, 6), F16)
dB = n("Sub", [kBL, kBR], (1, 1, 1, 1), F16)
Qb = n("Add", [n("Mul", [qc, dB], (1, 1, 1, 6), F16), kBR], (1, 1, 1, 6), F16)
dQ = n("Sub", [Qt, Qb], (1, 1, 1, 6), F16)
Q = n("Add", [n("Mul", [qr, dQ], (1, 1, 6, 6), F16), Qb], (1, 1, 6, 6), F16)
V = n("Mul", [P6, Q], (1, 1, 6, 6), F16)
eq = n("Equal", [V, pal], (1, 10, 6, 6), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task189",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task189_quadkey.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task189_quadkey.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task189.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task189_quadkey.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

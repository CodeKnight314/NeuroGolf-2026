"""task263: 3-5 panels of 3x3 (stacked along one axis, distinct colors);
majority share an occupancy pattern; output = the odd panel (with color).
Verified 267/267.

065-family deviation on the CH0 (empty) plane — no occupancy build needed:
z = ch0 slice 15x15, conditional Transpose, top 3 rows -> (1,1,3,15);
Reshape to (1,1,3,5,3) = the panel stack (contiguity does the gather);
dev_i = sum|N*z_i - sum(z)|; validity = 3i < W (index-based, so out-of-grid
zeros never matter); winner = ArgMax. Crop = dynamic 3-axis Slice of input
at Where(horiz, (0,3w), (3w,0)) -> chiota Conv -> Equal at 3x3 (90B) +
free bool-Pad.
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


s000 = ini([0, 0, 0], np.int64); e1515 = ini([1, 15, 15], np.int64)
ax123 = ini([1, 2, 3], np.int64)
ax23 = ini([2, 3], np.int64)
s0 = ini([0], np.int64); e3 = ini([3], np.int64); ax2v = ini([2], np.int64)
sh553 = ini([1, 1, 3, 5, 3], np.int64)
chiW = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
c3f = ini([3.0]); chalf = ini([0.5])
c35 = ini([3.5])
pidx3 = ini((np.arange(5) * 3).reshape(1, 1, 1, 5, 1).astype(np.float16),
            np.float16)
cm1h = ini([-1.0], np.float16)
sh1 = ini([1], np.int64)
ext133 = ini([1, 3, 3], np.int64)
zf = ini([0.0])
padsb = ini([0, 0, 0, 0, 0, 0, 27, 27], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

# H, W, orientation, N
rocc = n("ReduceMax", ["input"], (1, 1, 30, 1), axes=[1, 3], keepdims=1)
cocc = n("ReduceMax", ["input"], (1, 1, 1, 30), axes=[1, 2], keepdims=1)
Hf = n("ReduceSum", [rocc, ax23], (1, 1, 1, 1), keepdims=1)
Wf = n("ReduceSum", [cocc, ax23], (1, 1, 1, 1), keepdims=1)
horizb = n("Greater", [Wf, c35], (1, 1, 1, 1), BOOL)
Wn = n("Where", [horizb, Wf, Hf], (1, 1, 1, 1))
Nf = n("Div", [Wn, c3f], (1, 1, 1, 1))
Nh = n("Cast", [Nf], (1, 1, 1, 1), F16, to=F16)
Wnh = n("Cast", [Wn], (1, 1, 1, 1), F16, to=F16)

# ch0 plane, normalized horizontal, top 3 rows, panel stack
z15 = n("Slice", ["input", s000, e1515, ax123], (1, 1, 15, 15))
z15h = n("Cast", [z15], (1, 1, 15, 15), F16, to=F16)
zT = n("Transpose", [z15h], (1, 1, 15, 15), F16, perm=[0, 1, 3, 2])
zn0 = n("Where", [horizb, z15h, zT], (1, 1, 15, 15), F16)
zn = n("Slice", [zn0, s0, e3, ax2v], (1, 1, 3, 15), F16)
P = n("Reshape", [zn, sh553], (1, 1, 3, 5, 3), F16)
S = n("ReduceSum", [P, ini([3], np.int64)], (1, 1, 3, 1, 3), F16,
      keepdims=1)
NP = n("Mul", [P, Nh], (1, 1, 3, 5, 3), F16)
Dv = n("Sub", [NP, S], (1, 1, 3, 5, 3), F16)
Av = n("Abs", [Dv], (1, 1, 3, 5, 3), F16)
dev = n("ReduceSum", [Av, ini([2, 4], np.int64)], (1, 1, 1, 5, 1), F16,
        keepdims=1)
vb = n("Less", [pidx3, Wnh], (1, 1, 1, 5, 1), BOOL)
devm = n("Where", [vb, dev, cm1h], (1, 1, 1, 5, 1), F16)
w = n("ArgMax", [devm], (1, 1, 1, 1, 1), I64, axis=3, keepdims=1)
wf = n("Cast", [w], (1, 1, 1, 1, 1), to=F32)
w3 = n("Mul", [wf, c3f], (1, 1, 1, 1, 1))

# crop the winner panel in ORIGINAL orientation
r0s = n("Where", [horizb, zf, w3], (1, 1, 1, 1, 1))
c0s = n("Where", [horizb, w3, zf], (1, 1, 1, 1, 1))


def i1(x):
    return n("Reshape", [n("Cast", [x], (1, 1, 1, 1, 1), I64, to=I64), sh1],
             (1,), I64)


zi = ini([0], np.int64)
st = n("Concat", [zi, i1(r0s), i1(c0s)], (3,), I64, axis=0)
en = n("Add", [st, ini([10, 3, 3], np.int64)], (3,), I64)
crop = n("Slice", ["input", st, en, ax123], (1, 10, 3, 3))
Vf = n("Conv", [crop, chiW], (1, 1, 3, 3))
V = n("Cast", [Vf], (1, 1, 3, 3), F16, to=F16)
eq = n("Equal", [V, pal], (1, 10, 3, 3), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task263",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task263_oddpanel.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task263_oddpanel.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task263.json"))
    bad = tot_ = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            tot_ += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot_-bad}/{tot_}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task263_oddpanel.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

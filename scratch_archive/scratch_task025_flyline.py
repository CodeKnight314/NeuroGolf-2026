"""task025 v3: scattered cells fly perpendicular to their color's full
line, landing adjacent on their own side; colors without a line vanish;
lines stay. 266/266.

Whole output = ONE free Equal(chiota, VN) against a (30,30) f16 value
plane with NaN out-of-grid sentinels (removal of unmatched scatter is
free — VN never copies input).
VN = Sum( side-einsum_v, side-einsum_h, lineV (30,), lineH (30,1) ).
Unified line position Lv (10,) works for row OR col lines; per-grid
orientation gates via hv*isV / hv*isH channel weights. Side existence
= Greater(einsum("bvrc,tvc->tvr", input, GL), .5) with GL the stacked
[c>L]/[c<L] interval masks; landing columns E2 = [d == L+-1].
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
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


iota30 = ini(np.arange(30, dtype=np.float32))
ones30 = ini(np.ones(30, np.float32))
iotaC113 = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 30))
iotaC13 = ini(np.arange(30, dtype=np.float32).reshape(1, 30))
chio = ini(np.arange(10, dtype=np.float32))
chioh = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
            np.float16)
e0_100 = ini(np.array([100.0] + [0.0] * 9, np.float32).reshape(10, 1))
ar30 = np.arange(30, dtype=np.float32)
iotaPM = ini(np.stack([ar30, -ar30]).reshape(2, 1, 30))
chalf = ini([0.5])
c1f = ini([1.0])
nanh = ini([np.nan], np.float16)
sh101 = ini([10, 1], np.int64)
sh1101 = ini([1, 10, 1], np.int64)
sh301 = ini([30, 1], np.int64)
sh130 = ini([1, 30], np.int64)
sh1 = ini([1], np.int64)

# grid extent + per-axis channel sums
roccS = n("Einsum", ["input"], (30,), equation="bvrc->r")
coccS = n("Einsum", ["input"], (30,), equation="bvrc->c")
roccb = n("Greater", [roccS, chalf], (30,), BOOL)
coccb = n("Greater", [coccS, chalf], (30,), BOOL)
roccf = n("Cast", [roccb], (30,), to=TP.FLOAT)
coccf = n("Cast", [coccb], (30,), to=TP.FLOAT)
ax0v = ini([0], np.int64)
Hs = n("ReduceSum", [roccf, ax0v], (1,), keepdims=1)
Ws = n("ReduceSum", [coccf, ax0v], (1,), keepdims=1)

colsum = n("Einsum", ["input"], (10, 30), equation="bvrc->vc")
rowsum = n("Einsum", ["input"], (10, 30), equation="bvrc->vr")

# full-line indicators (ch0 disabled via +100 in the target)
Hadj = n("Add", [Hs, e0_100], (10, 1))
Wadj = n("Add", [Ws, e0_100], (10, 1))
ffv = n("Cast", [n("Equal", [colsum, Hadj], (10, 30), BOOL)], (10, 30),
        to=TP.FLOAT)
ffh = n("Cast", [n("Equal", [rowsum, Wadj], (10, 30), BOOL)], (10, 30),
        to=TP.FLOAT)

# unified line position + existence + orientation
LvA = n("Einsum", [ffv, iota30], (10,), equation="vc,c->v")
LvB = n("Einsum", [ffh, iota30], (10,), equation="vc,c->v")
Lvf = n("Add", [LvA, LvB], (10,))
hasA = n("Einsum", [ffv, ones30], (10,), equation="vc,c->v")
hasB = n("Einsum", [ffh, ones30], (10,), equation="vc,c->v")
hasv = n("Add", [hasA, hasB], (10,))
isVk = n("ReduceMax", [ffv], (1, 1), axes=[0, 1], keepdims=1)
isV = n("Reshape", [isVk, sh1], (1,))
isH = n("Sub", [c1f, isV], (1,))

# side interval masks GL (2,10,30) and landing positions E2
Lv2 = n("Reshape", [Lvf, sh101], (10, 1))
Lp1 = n("Reshape", [n("Add", [Lv2, c1f], (10, 1)), sh1101], (1, 10, 1))
Lm1 = n("Reshape", [n("Sub", [Lv2, c1f], (10, 1)), sh1101], (1, 10, 1))
# [c >= L+1] stacked with [c <= L-1] == [-c >= 1-L] in ONE GreaterOrEqual
oneML = n("Reshape", [n("Sub", [c1f, Lv2], (10, 1)), sh1101], (1, 10, 1))
rhs2 = n("Concat", [Lp1, oneML], (2, 10, 1), axis=0)
m2 = n("Concat", [Lp1, Lm1], (2, 10, 1), axis=0)
GLc = n("GreaterOrEqual", [iotaPM, rhs2], (2, 10, 30), BOOL)
GL = n("Cast", [GLc], (2, 10, 30), to=TP.FLOAT)
E2b = n("Equal", [iotaC113, m2], (2, 10, 30), BOOL)
E2h = n("Cast", [E2b], (2, 10, 30), F16, to=F16)
lineEb = n("Equal", [iotaC13, Lv2], (10, 30), BOOL)
lineEh = n("Cast", [lineEb], (10, 30), F16, to=F16)

# side existence per (t, v, perpendicular index)
SCv = n("Einsum", ["input", GL], (2, 10, 30), equation="bvrc,tvc->tvr")
SCh = n("Einsum", ["input", GL], (2, 10, 30), equation="bvrc,tvr->tvc")
Svh = n("Cast", [n("Greater", [SCv, chalf], (2, 10, 30), BOOL)],
        (2, 10, 30), F16, to=F16)
Shh = n("Cast", [n("Greater", [SCh, chalf], (2, 10, 30), BOOL)],
        (2, 10, 30), F16, to=F16)

# channel weights gated by orientation
hv = n("Mul", [chio, hasv], (10,))
hvV = n("Cast", [n("Mul", [hv, isV], (10,))], (10,), F16, to=F16)
hvH = n("Cast", [n("Mul", [hv, isH], (10,))], (10,), F16, to=F16)

# value plane
VNv = n("Einsum", [Svh, E2h, hvV], (30, 30), F16, equation="tvr,tvd,v->rd")
VNh = n("Einsum", [Shh, E2h, hvH], (30, 30), F16, equation="tvc,tvs,v->sc")
lvV = n("Einsum", [lineEh, hvV], (30,), F16, equation="vd,v->d")
lvH0 = n("Einsum", [lineEh, hvH], (30,), F16, equation="vd,v->d")
lvH = n("Reshape", [lvH0, sh301], (30, 1), F16)
VNs = n("Sum", [VNv, VNh, lvV, lvH], (30, 30), F16)

rb31 = n("Reshape", [roccb, sh301], (30, 1), BOOL)
cb13 = n("Reshape", [coccb, sh130], (1, 30), BOOL)
ing = n("And", [rb31, cb13], (30, 30), BOOL)
VN = n("Where", [ing, VNs, nanh], (30, 30), F16)
n("Equal", [chioh, VN], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task025",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task025_flyline.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task025_flyline.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task025.json"))
    bad = tot_ = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            gg = np.array(ex["input"])
            if max(gg.shape) > 30:
                continue
            tot_ += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot_-bad}/{tot_}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task025_flyline.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

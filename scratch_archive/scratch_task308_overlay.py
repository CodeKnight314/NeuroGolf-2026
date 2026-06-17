"""task308: uniform bg + sparse noise; each noise color's cells form a
symmetric pattern inside ONE k x k block (k = output size = max bbox
span); output = overlay of all colors' patterns at rel positions,
anchored at bbox CENTER - (k-1)/2 (NOT bbox min); uncovered -> bg.
266/266.

Batched per-color reads: Gather rows (10,5,20) + GatherElements cols
(10,5,5) off the value-plane einsum; m = Equal(X, chiota); overlay =
einsum("uij,u->ij", m, u*[u!=bg]); Where(0->bg); NaN beyond k;
Equal(chiota, VN) + free bool-Pad.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
I32 = TP.INT32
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


N = 20
E20 = ini(np.eye(N, 30, dtype=np.float32))
chio = ini(np.arange(10, dtype=np.float32))
chiov = ini(np.arange(10, dtype=np.float16).reshape(10, 1, 1),
            np.float16)
chioh = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
            np.float16)
iota7 = ini(np.arange(7, dtype=np.float32).reshape(1, 7))
cv77 = ini(np.zeros((1, 7, 7), np.float32) + np.arange(7, dtype=np.float32).reshape(1, 1, 7))
i7r = ini(np.arange(7, dtype=np.float32).reshape(7, 1))
i7c = ini(np.arange(7, dtype=np.float32).reshape(1, 7))
chalf = ini([0.5])
c1f = ini([1.0])
mneg = ini([-100.0])
cNm1 = ini([float(N - 1)])
nanh = ini([np.nan], np.float16)
zeroh = ini([0.0], np.float16)
sh101 = ini([10, 1], np.int64)
sh1011 = ini([10, 1, 1], np.int64)
ax1 = ini([1], np.int64)

VP = n("Einsum", [E20, "input", E20, chio], (N, N),
       equation="ih,bchw,jw,c->ij")
VPh = n("Cast", [VP], (N, N), F16, to=F16)

# per-channel presence profiles
P = n("Einsum", ["input"], (10, 30), equation="bchw->ch")
Q = n("Einsum", ["input"], (10, 30), equation="bchw->cw")
Pb = n("Greater", [P, chalf], (10, 30), BOOL)
Qb = n("Greater", [Q, chalf], (10, 30), BOOL)
# rmin/rmax via Where + ReduceMax (einsum can't do min/max)
i30p = ini(np.arange(30, dtype=np.float16).reshape(1, 30), np.float16)
i30n = ini(-np.arange(30, dtype=np.float16).reshape(1, 30), np.float16)
mnegh = ini([-100.0], np.float16)
WrP = n("Where", [Pb, i30p, mnegh], (10, 30), F16)
WrN = n("Where", [Pb, i30n, mnegh], (10, 30), F16)
WcP = n("Where", [Qb, i30p, mnegh], (10, 30), F16)
WcN = n("Where", [Qb, i30n, mnegh], (10, 30), F16)
rmax = n("Cast", [n("ReduceMax", [WrP], (10, 1), F16, axes=[1],
                    keepdims=1)], (10, 1), to=F32)
rmin = n("Neg", [n("Cast", [n("ReduceMax", [WrN], (10, 1), F16,
                              axes=[1], keepdims=1)], (10, 1),
                   to=F32)], (10, 1))
cmax = n("Cast", [n("ReduceMax", [WcP], (10, 1), F16, axes=[1],
                    keepdims=1)], (10, 1), to=F32)
cmin = n("Neg", [n("Cast", [n("ReduceMax", [WcN], (10, 1), F16,
                              axes=[1], keepdims=1)], (10, 1),
                   to=F32)], (10, 1))

# bg = channel with max count
cntc = n("Einsum", ["input"], (10,), equation="bchw->c")
bg = n("ArgMax", [cntc], (1,), I64, axis=0, keepdims=1)
bgf = n("Cast", [bg], (1,), to=F32)

# k = max span over non-bg present channels (mask absent/bg with -100)
spanr = n("Sub", [rmax, rmin], (10, 1))
spanc = n("Sub", [cmax, cmin], (10, 1))
sp = n("Max", [spanr, spanc], (10, 1))
isbg = n("Equal", [n("Reshape", [chio, sh101], (10, 1)), bgf],
         (10, 1), BOOL)
present = n("Greater", [n("Reshape", [cntc, sh101], (10, 1)), chalf],
            (10, 1), BOOL)
use = n("And", [present, n("Not", [isbg], (10, 1), BOOL)], (10, 1),
        BOOL)
spm = n("Where", [use, sp, mneg], (10, 1))
km1 = n("ReduceMax", [spm], (1, 1), axes=[0, 1], keepdims=1)
kf = n("Add", [n("Reshape", [km1, ini([1], np.int64)], (1,)), c1f],
       (1,))

# anchors = (rmin + rmax - (k-1)) / 2, junk-clamped via Abs + Min
km1v = n("Sub", [kf, c1f], (1,))
ar = n("Mul", [n("Sub", [n("Add", [rmin, rmax], (10, 1)), km1v],
               (10, 1)), chalf], (10, 1))
ac = n("Mul", [n("Sub", [n("Add", [cmin, cmax], (10, 1)), km1v],
               (10, 1)), chalf], (10, 1))
arc = n("Min", [n("Abs", [ar], (10, 1)), cNm1], (10, 1))
acc = n("Min", [n("Abs", [ac], (10, 1)), cNm1], (10, 1))

# batched reads X (10,5,5)
RI = n("Cast", [n("Min", [n("Add", [arc, iota7], (10, 7)), cNm1],
                 (10, 7))], (10, 7), I32, to=I32)
G1 = n("Gather", [VPh, RI], (10, 7, N), F16, axis=0)
cv17 = ini(np.arange(7, dtype=np.float32).reshape(1, 1, 7))
ci3 = n("Min", [n("Add", [n("Reshape", [acc, sh1011], (10, 1, 1)),
                          cv17], (10, 1, 7)), cNm1], (10, 1, 7))
CIs = n("Cast", [ci3], (10, 1, 7), I32, to=I32)
shE = ini([10, 7, 7], np.int64)
CI = n("Expand", [CIs, shE], (10, 7, 7), I32)
X = n("GatherElements", [G1, CI], (10, 7, 7), F16, axis=2)

# per-color membership and weighted overlay
m = n("Equal", [X, chiov], (10, 7, 7), BOOL)
mf = n("Cast", [m], (10, 7, 7), F16, to=F16)
usef = n("Cast", [use], (10, 1), to=F32)
wu = n("Mul", [n("Reshape", [usef, ini([10], np.int64)], (10,)), chio],
       (10,))
wuh = n("Cast", [wu], (10,), F16, to=F16)
VN0 = n("Einsum", [mf, wuh], (7, 7), F16, equation="uij,u->ij")

# uncovered -> bg; beyond k -> NaN
bgh = n("Cast", [bgf], (1,), F16, to=F16)
VN1 = n("Where", [n("Equal", [VN0, zeroh], (7, 7), BOOL), bgh, VN0],
        (7, 7), F16)
ikr = n("Less", [i7r, kf], (7, 1), BOOL)
ikc = n("Less", [i7c, kf], (1, 7), BOOL)
ink = n("And", [ikr, ikc], (7, 7), BOOL)
VN = n("Where", [ink, VN1, nanh], (7, 7), F16)
eq = n("Equal", [chioh, VN], (1, 10, 7, 7), BOOL)
padsO = ini([0, 0, 0, 0, 0, 0, 23, 23], np.int64)
n("Pad", [eq, padsO], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task308",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task308_overlay.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task308_overlay.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task308.json"))
    bad = tot = 0
    for sp_ in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp_, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", sp_, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task308_overlay.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

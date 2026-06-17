"""task328: 2-4 colored cells at the corners of an NxN grid. Each cell is
owned by the nearest corner (euclidean, strict; ties blank) and painted the
owner's color iff chebyshev distance from the owner is even. 267/267 numpy.

v2 (was 40447): N<=18 so the whole pipeline runs on an 18x18 canvas;
Equal palette at 18x18 + bool-Pad free output (the Equal was the free op
before, but 30x30 intermediates dominated). Corner-column slice is one
2-axis Slice (1,10,18,1).

Stacked (1,4,...) design, corner order [TL, TR, BL, BR]:
- ownership: own_k = [X_k<0]&[Y_k<0]&[X_k+Y_k<0] with X=+-(2r-(N-1)),
  Y=+-(2c-(N-1)); absent neighbors fold in as +1000 thresholds; strict Less
  makes Voronoi ties blank automatically.
- ring parity: P0 = [max(r,c) even] bool initializer (324 params) +
  reflected Gathers for TR/BL/BR.
- V = Conv(cast(own&P), corner values+100, 1x1) + 100*outside sentinels;
  Equal(V, [0,101..109]) at 18x18; bool-Pad to 30x30 free.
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


K = 18
s00 = ini([0, 0], np.int64); eK1 = ini([K, 1], np.int64)
ax23v = ini([2, 3], np.int64)
s0 = ini([0], np.int64); s1 = ini([1], np.int64)
ax2v = ini([2], np.int64)
ax123 = ini([1, 2, 3], np.int64); ax3 = ini([3], np.int64)
shp1 = ini([1], np.int64)
shp_k4 = ini([1, 1, 10, 4], np.int64)
shp_c4 = ini([1, 4, 1, 1], np.int64)
c1 = ini([1.0]); chalf = ini([0.5]); c100 = ini([100.0])
c1000h = ini([1000.0], np.float16)
c2h = ini([2.0], np.float16)
c100h = ini([100.0], np.float16)
vals10 = ini(np.arange(10, dtype=np.float32).reshape(1, 1, 1, 10))
nz10 = ini(np.array([0] + [1] * 9, np.float32).reshape(1, 1, 1, 10))
permH = ini([1, 0, 3, 2], np.int64)
permV = ini([2, 3, 0, 1], np.int64)
permD = ini([3, 2, 1, 0], np.int64)
riota = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
ciota = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
p0 = np.maximum(np.arange(K)[:, None], np.arange(K)[None, :]) % 2 == 0
P0 = ini(p0.reshape(1, 1, K, K), bool)
iotaK = ini(np.arange(K, dtype=np.float32).reshape(1, 1, 1, K))
shpK = ini([K], np.int64)
pal = ini(np.array([0] + [100 + v for v in range(1, 10)],
                   np.float16).reshape(1, 10, 1, 1), np.float16)
padsf = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
c100s = ini(np.float16(100.0), np.float16)

# --- N and corner reads ---
tot = n("ReduceSum", ["input", ax123], (1, 1, 1, 1), keepdims=1)
Nf = n("Sqrt", [tot], (1, 1, 1, 1))
N1f = n("Sub", [Nf, c1], (1, 1, 1, 1))
N1i = n("Cast", [N1f], (1, 1, 1, 1), I64, to=I64)
Ni = n("Cast", [Nf], (1, 1, 1, 1), I64, to=I64)
N1i1 = n("Reshape", [N1i, shp1], (1,), I64)
Ni1 = n("Reshape", [Ni, shp1], (1,), I64)
colp = n("Slice", ["input", s00, eK1, ax23v], (1, 10, K, 1))
rowp = n("ReduceSum", ["input", ax3], (1, 10, 30, 1), keepdims=1)
TL = n("Slice", [colp, s0, s1, ax2v], (1, 10, 1, 1))
BL = n("Slice", [colp, N1i1, Ni1, ax2v], (1, 10, 1, 1))
r0 = n("Slice", [rowp, s0, s1, ax2v], (1, 10, 1, 1))
rN1 = n("Slice", [rowp, N1i1, Ni1, ax2v], (1, 10, 1, 1))
TR = n("Sub", [r0, TL], (1, 10, 1, 1))
BR = n("Sub", [rN1, BL], (1, 10, 1, 1))
K4 = n("Concat", [TL, TR, BL, BR], (1, 10, 1, 4), axis=3)
K4r = n("Reshape", [K4, shp_k4], (1, 1, 10, 4))
vals4 = n("MatMul", [vals10, K4r], (1, 1, 1, 4))
pres4 = n("MatMul", [nz10, K4r], (1, 1, 1, 4))
presB = n("Greater", [pres4, chalf], (1, 1, 1, 4), BOOL)
presK = n("Reshape", [presB, shp_c4], (1, 4, 1, 1), BOOL)
pres4h = n("Cast", [pres4], (1, 1, 1, 4), F16, to=F16)


# thresholds 1000*(1 - present[neighbor]) as (1,4,1,1) f16
def thr(perm):
    g = n("Gather", [pres4h, perm], (1, 1, 1, 4), F16, axis=3)
    gn = n("Neg", [g], (1, 1, 1, 4), F16)
    one_m = n("Add", [gn, ini([1.0], np.float16)], (1, 1, 1, 4), F16)
    big = n("Mul", [one_m, c1000h], (1, 1, 1, 4), F16)
    return n("Reshape", [big, shp_c4], (1, 4, 1, 1), F16)


thrX = thr(permV)
thrY = thr(permH)
thrD = thr(permD)

# --- x, y stacks ---
N1h = n("Cast", [N1f], (1, 1, 1, 1), F16, to=F16)
Nh = n("Cast", [Nf], (1, 1, 1, 1), F16, to=F16)
r2 = n("Mul", [riota, c2h], (1, 1, K, 1), F16)
x = n("Sub", [r2, N1h], (1, 1, K, 1), F16)
c2c = n("Mul", [ciota, c2h], (1, 1, 1, K), F16)
y = n("Sub", [c2c, N1h], (1, 1, 1, K), F16)
nx = n("Neg", [x], (1, 1, K, 1), F16)
ny = n("Neg", [y], (1, 1, 1, K), F16)
Xs = n("Concat", [x, x, nx, nx], (1, 4, K, 1), F16, axis=1)
Ys = n("Concat", [y, ny, y, ny], (1, 4, 1, K), F16, axis=1)
NegYs = n("Neg", [Ys], (1, 4, 1, K), F16)

# --- ownership ---
# no r<N / c<N bound Ands: outside-grid paint lands at 200+v / 300+v after
# the +100 sentinels, which matches nothing in the palette anyway
Lx = n("Less", [Xs, thrX], (1, 4, K, 1), BOOL)
LxP = n("And", [Lx, presK], (1, 4, K, 1), BOOL)
LyP = n("Less", [Ys, thrY], (1, 4, 1, K), BOOL)
NegYs2 = n("Add", [NegYs, thrD], (1, 4, 1, K), F16)
Lxy = n("Less", [Xs, NegYs2], (1, 4, K, K), BOOL)
own1 = n("And", [LxP, LyP], (1, 4, K, K), BOOL)
own2 = n("And", [own1, Lxy], (1, 4, K, K), BOOL)

# --- ring parity: P0[r,c]=[max(r,c) even] const + reflected Gathers ---
rev0 = n("Sub", [N1f, iotaK], (1, 1, 1, K))
revi = n("Cast", [rev0], (1, 1, 1, K), I64, to=I64)
idxrev = n("Reshape", [revi, shpK], (K,), I64)
PTR = n("Gather", [P0, idxrev], (1, 1, K, K), BOOL, axis=3)
PBL = n("Gather", [P0, idxrev], (1, 1, K, K), BOOL, axis=2)
PBR = n("Gather", [PBL, idxrev], (1, 1, K, K), BOOL, axis=3)
P = n("Concat", [P0, PTR, PBL, PBR], (1, 4, K, K), BOOL, axis=1)
ownP = n("And", [own2, P], (1, 4, K, K), BOOL)

# --- value plane + finish ---
ownPf = n("Cast", [ownP], (1, 4, K, K), F16, to=F16)
vals4p = n("Add", [vals4, c100], (1, 1, 1, 4))
vals4h = n("Cast", [vals4p], (1, 1, 1, 4), F16, to=F16)
valW = n("Reshape", [vals4h, shp_c4], (1, 4, 1, 1), F16)
V = n("Conv", [ownPf, valW], (1, 1, K, K), F16)
rge = n("GreaterOrEqual", [riota, Nh], (1, 1, K, 1), BOOL)
rgef = n("Cast", [rge], (1, 1, K, 1), F16, to=F16)
r100 = n("Mul", [rgef, c100h], (1, 1, K, 1), F16)
cge = n("GreaterOrEqual", [ciota, Nh], (1, 1, 1, K), BOOL)
cgef = n("Cast", [cge], (1, 1, 1, K), F16, to=F16)
c100c = n("Mul", [cgef, c100h], (1, 1, 1, K), F16)
V2 = n("Add", [V, r100], (1, 1, K, K), F16)
V3 = n("Add", [V2, c100c], (1, 1, K, K), F16)
# pad the f16 plane (1800B) instead of the bool palette stack (3240B);
# pad value 100 matches nothing in pal, Equal at 30x30 is the free output
V30 = n("Pad", [V3, padsf, c100s], (1, 1, 30, 30), F16)
n("Equal", [V30, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task328",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task328_cornerspiral.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task328_cornerspiral.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task328.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task328_cornerspiral.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

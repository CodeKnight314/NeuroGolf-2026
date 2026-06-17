"""task051: arrow + marker ray (numpy-verified 265/265). Grids
10..20 x 10..20. Marker = color with count 1; body = the other
color (arrow). Ray of marker color from beyond the body's far
extent along the marker's row/col to the grid edge. Direction:
axis = argmax |body-centroid - marker| (sum form, no division),
sign = sign of the offset.

Golf vs banked (22066): 20-frame V1 einsum; ALL geometry on row/col
count VECTORS (40B) — centroid sums, extents, marker pos (one-hot
row sums x iota); ray = ONE outer product A(x)B with A,B pre-blended
by the vert flag (cross terms vanish since one branch is zeroed);
in-grid gate via bool And.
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
cnt_ = 0
N = 20


def ini(arr, dtype=np.float32, name=None):
    global cnt_
    nm = name or f"i{cnt_}"
    cnt_ += 1
    inits.append(onnx.numpy_helper.from_array(np.asarray(arr, dtype), nm))
    return nm


def n(op, ins, shape, tp=TP.FLOAT, out=None, **attrs):
    global cnt_
    nm = out or f"t{cnt_}"
    cnt_ += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


E20 = ini(np.eye(N, 30, dtype=np.float32))
ar1_10 = ini(np.arange(1, 11, dtype=np.float32))
onex = ini([1.0])
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
arCh = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
arCh0 = ini(np.r_[0.0, np.arange(2, 11)].astype(np.float16)
            .reshape(1, 10, 1, 1), np.float16)
onef = ini(np.float32(1.0))
c15f = ini(np.float32(1.5))
halfh = ini(np.float16(0.5), np.float16)
c19h = ini(np.float16(19.0), np.float16)
oneh = ini(np.float16(1.0), np.float16)
ax23 = ini([2, 3], np.int64)
ax3 = ini([3], np.int64)
ax2 = ini([2], np.int64)
ax1 = ini([1], np.int64)
pad30 = ini([0, 0, 0, 0, 0, 0, 10, 10], np.int64)
iotaR = ini(np.arange(N, dtype=np.float16).reshape(1, 1, N, 1),
            np.float16)
iotaC = ini(np.arange(N, dtype=np.float16).reshape(1, 1, 1, N),
            np.float16)

S1 = (1, 1, N, N)
SS = (1, 1, 1, 1)
SR = (1, 1, N, 1)
SC = (1, 1, 1, N)

V = n("Einsum", [E20, "input", E20, ar1_10, onex], S1,
      equation="ih,bchw,jw,c,x->bxij")
Vh = n("Cast", [V], S1, F16, to=F16)
ingb = n("Greater", [Vh, halfh], S1, BOOL)

# marker / body colors from raw channel counts
counts = n("ReduceSum", ["input", ax23], (1, 10, 1, 1), F32,
           keepdims=1)
single16 = n("Cast", [n("Equal", [counts, onef], (1, 10, 1, 1),
                        BOOL)], (1, 10, 1, 1), F16, to=F16)
multi16 = n("Cast", [n("Greater", [counts, c15f], (1, 10, 1, 1),
                       BOOL)], (1, 10, 1, 1), F16, to=F16)
mval = n("ReduceSum", [n("Mul", [arCh, single16], (1, 10, 1, 1),
                         F16), ax1], SS, F16, keepdims=1)
bval = n("ReduceSum", [n("Mul", [arCh0, multi16], (1, 10, 1, 1),
                         F16), ax1], SS, F16, keepdims=1)

m16 = n("Cast", [n("Equal", [Vh, mval], S1, BOOL)], S1, F16, to=F16)
b16 = n("Cast", [n("Equal", [Vh, bval], S1, BOOL)], S1, F16, to=F16)

# row/col count vectors carry ALL geometry
mrow = n("ReduceSum", [m16, ax3], SR, F16, keepdims=1)
mcol = n("ReduceSum", [m16, ax2], SC, F16, keepdims=1)
brow = n("ReduceSum", [b16, ax3], SR, F16, keepdims=1)
bcol = n("ReduceSum", [b16, ax2], SC, F16, keepdims=1)

r1f = n("ReduceSum", [n("Mul", [mrow, iotaR], SR, F16), ax2], SS,
        F16, keepdims=1)
c1f = n("ReduceSum", [n("Mul", [mcol, iotaC], SC, F16), ax3], SS,
        F16, keepdims=1)

cntb = n("ReduceSum", [brow, ax2], SS, F16, keepdims=1)
sumR = n("ReduceSum", [n("Mul", [brow, iotaR], SR, F16), ax2], SS,
         F16, keepdims=1)
sumC = n("ReduceSum", [n("Mul", [bcol, iotaC], SC, F16), ax3], SS,
         F16, keepdims=1)
dR = n("Sub", [sumR, n("Mul", [cntb, r1f], SS, F16)], SS, F16)
dC = n("Sub", [sumC, n("Mul", [cntb, c1f], SS, F16)], SS, F16)
vert16 = n("Cast", [n("Greater", [n("Abs", [dR], SS, F16),
                                  n("Abs", [dC], SS, F16)], SS,
                      BOOL)], SS, F16, to=F16)
nvert16 = n("Sub", [oneh, vert16], SS, F16)
posR16 = n("Cast", [n("Greater", [dR, halfh], SS, BOOL)], SS, F16,
           to=F16)
posC16 = n("Cast", [n("Greater", [dC, halfh], SS, BOOL)], SS, F16,
           to=F16)

# body extents from any-vectors
browa = n("Min", [brow, oneh], SR, F16)
bcola = n("Min", [bcol, oneh], SC, F16)
rmax = n("ReduceMax", [n("Mul", [browa, iotaR], SR, F16)], SS, F16,
         axes=[2], keepdims=1)
cmax = n("ReduceMax", [n("Mul", [bcola, iotaC], SC, F16)], SS, F16,
         axes=[3], keepdims=1)
rmin = n("Sub", [c19h, n("ReduceMax",
                         [n("Mul", [browa, n("Sub", [c19h, iotaR],
                                             SR, F16)], SR, F16)],
                         SS, F16, axes=[2], keepdims=1)], SS, F16)
cmin = n("Sub", [c19h, n("ReduceMax",
                         [n("Mul", [bcola, n("Sub", [c19h, iotaC],
                                             SC, F16)], SC, F16)],
                         SS, F16, axes=[3], keepdims=1)], SS, F16)


def cgt(iota, thr, shape):
    return n("Cast", [n("Greater", [iota, thr], shape, BOOL)], shape,
             F16, to=F16)


def clt(iota, thr, shape):
    return n("Cast", [n("Less", [iota, thr], shape, BOOL)], shape,
             F16, to=F16)


def ceq(iota, thr, shape):
    return n("Cast", [n("Equal", [iota, thr], shape, BOOL)], shape,
             F16, to=F16)


vmask = n("Add", [n("Mul", [cgt(iotaR, rmax, SR), posR16], SR, F16),
                  n("Mul", [clt(iotaR, rmin, SR),
                            n("Sub", [oneh, posR16], SS, F16)], SR,
                    F16)], SR, F16)
hmask = n("Add", [n("Mul", [cgt(iotaC, cmax, SC), posC16], SC, F16),
                  n("Mul", [clt(iotaC, cmin, SC),
                            n("Sub", [oneh, posC16], SS, F16)], SC,
                    F16)], SC, F16)
rowsel = ceq(iotaR, r1f, SR)
colsel = ceq(iotaC, c1f, SC)

# ONE outer product: A = vert?vmask:rowsel ; B = vert?colsel:hmask
A = n("Add", [n("Mul", [vmask, vert16], SR, F16),
              n("Mul", [rowsel, nvert16], SR, F16)], SR, F16)
B = n("Add", [n("Mul", [colsel, vert16], SC, F16),
              n("Mul", [hmask, nvert16], SC, F16)], SC, F16)
ray16 = n("Mul", [A, B], S1, F16)
rayb = n("And", [n("Greater", [ray16, halfh], S1, BOOL), ingb], S1,
         BOOL)

VO = n("Where", [rayb, mval, Vh], S1, F16)
VOp = n("Pad", [VO, pad30], (1, 1, 30, 30), F16)
n("Equal", [VOp, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task051",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task051_arrowray.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task051_arrowray.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task051.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task051_arrowray.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()

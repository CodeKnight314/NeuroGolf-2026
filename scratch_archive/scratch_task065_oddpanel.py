"""task065: (2k+1)x(2k+1) grid split by a center cross divider into four
kxk panels; output = the unique odd panel. Verified 266/266 numpy
(odd = argmax of sum|4P - (TL+TR+BL+BR)|: base panels deviate D, odd 3D).
k <= 7, grids <= 15x15.

IV = Conv(vals10) sliced to 15x15 f16. k = (N-1)/2 from occupancy. Panels
via clamped double-Gathers onto a 7x7 canvas (idx = Min(base+iota, lim) —
replicated cells masked out of the deviation sums by the valid kxk mask).
Select with Equal(dev, max) weights; V = sum w_i*P_i + 100 sentinels;
Equal palette at 7x7; bool-Pad free output.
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


K = 7
ax23 = ini([2, 3], np.int64)
E15 = ini(np.eye(15, 30, dtype=np.float32))
chio = ini(np.arange(10, dtype=np.float32))
onef = ini([1.0])
i7 = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
ci7 = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
oneh = ini([1.0], np.float16); c2h = ini([2.0], np.float16)
c4h = ini([4.0], np.float16); c100h = ini([100.0], np.float16)
sh7 = ini([K], np.int64)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

IV15 = n("Einsum", [E15, "input", E15, chio, onef], (1, 1, 15, 15),
         equation="ih,bchw,jw,c,x->bxij")
IVh = n("Cast", [IV15], (1, 1, 15, 15), F16, to=F16)

rocc = n("ReduceMax", ["input"], (1, 1, 30, 1), axes=[1, 3], keepdims=1)
Nn = n("ReduceSum", [rocc, ax23], (1, 1, 1, 1), keepdims=1)
Nh = n("Cast", [Nn], (1, 1, 1, 1), F16, to=F16)
km1 = n("Div", [n("Sub", [Nh, oneh], (1, 1, 1, 1), F16), c2h],
        (1, 1, 1, 1), F16)           # k as f16... (N-1)/2
kh = km1
khm1 = n("Sub", [kh, oneh], (1, 1, 1, 1), F16)
kp1 = n("Add", [kh, oneh], (1, 1, 1, 1), F16)
k2 = n("Mul", [kh, c2h], (1, 1, 1, 1), F16)


def gidx(base, lim):
    a = n("Add", [i7, base], (1, 1, K, 1), F16)
    m = n("Min", [a, lim], (1, 1, K, 1), F16)
    ii = n("Cast", [m], (1, 1, K, 1), I64, to=I64)
    return n("Reshape", [ii, sh7], (K,), I64)


zeroh = ini([0.0], np.float16)
idxA = gidx(zeroh, khm1)
idxB = gidx(kp1, k2)
GA = n("Gather", [IVh, idxA], (1, 1, K, 15), F16, axis=2)
GB = n("Gather", [IVh, idxB], (1, 1, K, 15), F16, axis=2)
TL = n("Gather", [GA, idxA], (1, 1, K, K), F16, axis=3)
TR = n("Gather", [GA, idxB], (1, 1, K, K), F16, axis=3)
BL = n("Gather", [GB, idxA], (1, 1, K, K), F16, axis=3)
BR = n("Gather", [GB, idxB], (1, 1, K, K), F16, axis=3)
A1 = n("Add", [TL, TR], (1, 1, K, K), F16)
A2 = n("Add", [BL, BR], (1, 1, K, K), F16)
A = n("Add", [A1, A2], (1, 1, K, K), F16)

vr = n("Less", [i7, kh], (1, 1, K, 1), BOOL)
vc = n("Less", [ci7, kh], (1, 1, 1, K), BOOL)
vb = n("And", [vr, vc], (1, 1, K, K), BOOL)
vf = n("Cast", [vb], (1, 1, K, K), F16, to=F16)

devs = []
for P in (TL, TR, BL, BR):
    p4 = n("Mul", [P, c4h], (1, 1, K, K), F16)
    df = n("Sub", [p4, A], (1, 1, K, K), F16)
    ab = n("Abs", [df], (1, 1, K, K), F16)
    msk = n("Mul", [ab, vf], (1, 1, K, K), F16)
    devs.append(n("ReduceSum", [msk, ax23], (1, 1, 1, 1), F16, keepdims=1))
mx = n("Max", [n("Max", [devs[0], devs[1]], (1, 1, 1, 1), F16),
               n("Max", [devs[2], devs[3]], (1, 1, 1, 1), F16)],
       (1, 1, 1, 1), F16)
V = None
for P, dv in zip((TL, TR, BL, BR), devs):
    wb = n("Equal", [dv, mx], (1, 1, 1, 1), BOOL)
    wf = n("Cast", [wb], (1, 1, 1, 1), F16, to=F16)
    pw = n("Mul", [P, wf], (1, 1, K, K), F16)
    V = pw if V is None else n("Add", [V, pw], (1, 1, K, K), F16)

rgb = n("GreaterOrEqual", [i7, kh], (1, 1, K, 1), BOOL)
rgf = n("Cast", [rgb], (1, 1, K, 1), F16, to=F16)
rg100 = n("Mul", [rgf, c100h], (1, 1, K, 1), F16)
cgb = n("GreaterOrEqual", [ci7, kh], (1, 1, 1, K), BOOL)
cgf = n("Cast", [cgb], (1, 1, 1, K), F16, to=F16)
cg100 = n("Mul", [cgf, c100h], (1, 1, 1, K), F16)
V1 = n("Add", [V, rg100], (1, 1, K, K), F16)
V2 = n("Add", [V1, cg100], (1, 1, K, K), F16)
eq = n("Equal", [V2, pal], (1, 10, K, K), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task065",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task065_oddpanel.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task065_oddpanel.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task065.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task065_oddpanel.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

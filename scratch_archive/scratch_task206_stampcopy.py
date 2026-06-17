"""task206: marker 5 at (mr,mc); copy the shape (bbox at (r0,c0)) so its
bbox lands at (mr-1, mc-1); remove marker; overlay (no conflicts in data ->
Max merge). Verified 266/266 numpy; grids <= 12x12.

12x12 crop. IV0 = IV - 5*ch5mask. Marker/bbox via profile ArgMax. Shift =
double Gather with idx = clamp(iota - d) plus OOB row/col masks (clamped
edge replication killed by the masks). V = Max(IV0, shifted); +100
sentinels; Equal palette at 12x12; bool-Pad free output.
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


K = 12
ax23 = ini([2, 3], np.int64)
ax123 = ini([1, 2, 3], np.int64)
vals10 = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
sK = ini([0, 0], np.int64); eK = ini([K, K], np.int64)
s5 = ini([5, 0, 0], np.int64); e5 = ini([6, K, K], np.int64)
iK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
ciK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
oneh = ini([1.0], np.float16); c5h = ini([5.0], np.float16)
chalf = ini([0.5], np.float16); zeroh = ini([0.0], np.float16)
c11h = ini([11.0], np.float16); cKh = ini([float(K)], np.float16)
c100h = ini([100.0], np.float16)
shK = ini([K], np.int64)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

E12 = ini(np.eye(12, 30, dtype=np.float32))
chio32 = ini(np.arange(10, dtype=np.float32))
onef32 = ini([1.0])
IV12 = n("Einsum", [E12, "input", E12, chio32, onef32], (1, 1, K, K),
         equation="ih,bchw,jw,c,x->bxij")
IVh = n("Cast", [IV12], (1, 1, K, K), F16, to=F16)
m5 = n("Slice", ["input", s5, e5, ax123], (1, 1, K, K))
m5h = n("Cast", [m5], (1, 1, K, K), F16, to=F16)
IV0 = n("Sub", [IVh, n("Mul", [m5h, c5h], (1, 1, K, K), F16)],
        (1, 1, K, K), F16)

rp5 = n("ReduceMax", [m5h], (1, 1, K, 1), F16, axes=[3], keepdims=1)
cp5 = n("ReduceMax", [m5h], (1, 1, 1, K), F16, axes=[2], keepdims=1)
mr = n("ArgMax", [rp5], (1, 1, 1, 1), I64, axis=2, keepdims=1)
mc = n("ArgMax", [cp5], (1, 1, 1, 1), I64, axis=3, keepdims=1)
mrh = n("Cast", [mr], (1, 1, 1, 1), F16, to=F16)
mch = n("Cast", [mc], (1, 1, 1, 1), F16, to=F16)

ob = n("Greater", [IV0, chalf], (1, 1, K, K), BOOL)
of = n("Cast", [ob], (1, 1, K, K), F16, to=F16)
rpo = n("ReduceMax", [of], (1, 1, K, 1), F16, axes=[3], keepdims=1)
cpo = n("ReduceMax", [of], (1, 1, 1, K), F16, axes=[2], keepdims=1)
r0 = n("ArgMax", [rpo], (1, 1, 1, 1), I64, axis=2, keepdims=1)
c0 = n("ArgMax", [cpo], (1, 1, 1, 1), I64, axis=3, keepdims=1)
r0h = n("Cast", [r0], (1, 1, 1, 1), F16, to=F16)
c0h = n("Cast", [c0], (1, 1, 1, 1), F16, to=F16)
dr = n("Sub", [n("Sub", [mrh, oneh], (1, 1, 1, 1), F16), r0h],
       (1, 1, 1, 1), F16)
dc = n("Sub", [n("Sub", [mch, oneh], (1, 1, 1, 1), F16), c0h],
       (1, 1, 1, 1), F16)


def shifted(d, iot, vert):
    a = n("Sub", [iot, d], (1, 1, K, 1) if vert else (1, 1, 1, K), F16)
    cl = n("Clip", [a, zeroh, c11h], (1, 1, K, 1) if vert else (1, 1, 1, K),
           F16)
    ii = n("Cast", [cl], (1, 1, K, 1) if vert else (1, 1, 1, K), I64, to=I64)
    idx = n("Reshape", [ii, shK], (K,), I64)
    okb = n("And", [n("GreaterOrEqual", [a, zeroh],
                      (1, 1, K, 1) if vert else (1, 1, 1, K), BOOL),
                    n("Less", [a, cKh],
                      (1, 1, K, 1) if vert else (1, 1, 1, K), BOOL)],
            (1, 1, K, 1) if vert else (1, 1, 1, K), BOOL)
    okf = n("Cast", [okb], (1, 1, K, 1) if vert else (1, 1, 1, K), F16,
            to=F16)
    return idx, okf


idxR, okR = shifted(dr, iK, True)
idxC, okC = shifted(dc, ciK, False)
G1 = n("Gather", [IV0, idxR], (1, 1, K, K), F16, axis=2)
G2 = n("Gather", [G1, idxC], (1, 1, K, K), F16, axis=3)
Vs = n("Mul", [n("Mul", [G2, okR], (1, 1, K, K), F16), okC],
       (1, 1, K, K), F16)
V = n("Max", [IV0, Vs], (1, 1, K, K), F16)

rocc = n("ReduceMax", ["input"], (1, 1, 30, 1), axes=[1, 3], keepdims=1)
cocc = n("ReduceMax", ["input"], (1, 1, 1, 30), axes=[1, 2], keepdims=1)
Hn = n("ReduceSum", [rocc, ax23], (1, 1, 1, 1), keepdims=1)
Wn = n("ReduceSum", [cocc, ax23], (1, 1, 1, 1), keepdims=1)
Hh = n("Cast", [Hn], (1, 1, 1, 1), F16, to=F16)
Wh = n("Cast", [Wn], (1, 1, 1, 1), F16, to=F16)
rgb = n("GreaterOrEqual", [iK, Hh], (1, 1, K, 1), BOOL)
rgf = n("Cast", [rgb], (1, 1, K, 1), F16, to=F16)
rg100 = n("Mul", [rgf, c100h], (1, 1, K, 1), F16)
cgb = n("GreaterOrEqual", [ciK, Wh], (1, 1, 1, K), BOOL)
cgf = n("Cast", [cgb], (1, 1, 1, K), F16, to=F16)
cg100 = n("Mul", [cgf, c100h], (1, 1, 1, K), F16)
V1 = n("Add", [V, rg100], (1, 1, K, K), F16)
V2 = n("Add", [V1, cg100], (1, 1, K, K), F16)
eq = n("Equal", [V2, pal], (1, 10, K, K), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task206",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task206_stampcopy.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task206_stampcopy.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task206.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task206_stampcopy.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

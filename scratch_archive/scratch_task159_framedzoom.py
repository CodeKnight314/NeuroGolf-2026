"""task159: a 3x3 shape (color != 2) and scattered 2-segments totalling the
perimeter of an NxN box (N = (count2+4)/4, N in {5,8,11,14}); output = NxN
with a 2-frame and the shape upscaled k=(N-2)/3 inside. Verified 265/265.

Color = max present non-2 channel; shape read via dynamic 3-axis Slice
[ch, r0, c0] (36B) after per-channel profile Gathers. Upscale = double
Gather with idx = Min(Floor((iota-1)/k), 2) (negative wrap at the frame row
is masked by the interior mask). V = Max(2*rim, c*G2*interior) + 100
sentinels; Equal palette at 14x14; bool-Pad free output.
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


K = 14
ax23 = ini([2, 3], np.int64)
ax123 = ini([1, 2, 3], np.int64)
ax1i = ini([1], np.int64)
shmask = ini(np.array([0, 1, 0, 1, 1, 1, 1, 1, 1, 1], np.float32)
             .reshape(1, 10, 1, 1))
chiota = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
chalf = ini([0.5], np.float32)
c4f = ini([4.0]); c2f = ini([2.0]); c3f = ini([3.0])
s2c = ini([2], np.int64); e3c = ini([3], np.int64)
iK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
ciK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
oneh = ini([1.0], np.float16); twoh = ini([2.0], np.float16)
c2hf = ini([2.0], np.float16)
zeroh = ini([0.0], np.float16)
c100h = ini([100.0], np.float16)
sh1 = ini([1], np.int64)
shKi = ini([K], np.int64)
one33 = ini([1, 3, 3], np.int64)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

cnts = n("ReduceSum", ["input", ax23], (1, 10, 1, 1), keepdims=1)
cnt2 = n("Slice", [cnts, s2c, e3c, ax1i], (1, 1, 1, 1))
Nf = n("Div", [n("Add", [cnt2, c4f], (1, 1, 1, 1)), c4f], (1, 1, 1, 1))
kf = n("Div", [n("Sub", [Nf, c2f], (1, 1, 1, 1)), c3f], (1, 1, 1, 1))
Nh = n("Cast", [Nf], (1, 1, 1, 1), F16, to=F16)
kh = n("Cast", [kf], (1, 1, 1, 1), F16, to=F16)

cm = n("Mul", [cnts, shmask], (1, 10, 1, 1))
pres = n("Greater", [cm, chalf], (1, 10, 1, 1), BOOL)
pf = n("Cast", [pres], (1, 10, 1, 1), to=F32)
cw = n("ReduceMax", [n("Mul", [chiota, pf], (1, 10, 1, 1))], (1, 1, 1, 1),
       axes=[1], keepdims=1)
cwh = n("Cast", [cw], (1, 1, 1, 1), F16, to=F16)
cwi = n("Reshape", [n("Cast", [cw], (1, 1, 1, 1), I64, to=I64), sh1],
        (1,), I64)

rprof = n("ReduceMax", ["input"], (1, 10, 30, 1), axes=[3], keepdims=1)
cprof = n("ReduceMax", ["input"], (1, 10, 1, 30), axes=[2], keepdims=1)
rpw = n("Gather", [rprof, cwi], (1, 1, 30, 1), axis=1)
cpw = n("Gather", [cprof, cwi], (1, 1, 1, 30), axis=1)
r0 = n("ArgMax", [rpw], (1, 1, 1, 1), I64, axis=2, keepdims=1)
c0 = n("ArgMax", [cpw], (1, 1, 1, 1), I64, axis=3, keepdims=1)
r01 = n("Reshape", [r0, sh1], (1,), I64)
c01 = n("Reshape", [c0, sh1], (1,), I64)
st = n("Concat", [cwi, r01, c01], (3,), I64, axis=0)
en = n("Add", [st, one33], (3,), I64)
shp = n("Slice", ["input", st, en, ax123], (1, 1, 3, 3))
shph = n("Cast", [shp], (1, 1, 3, 3), F16, to=F16)


def upidx(iot, shape):
    a = n("Sub", [iot, oneh], shape, F16)
    d = n("Div", [a, kh], shape, F16)
    f = n("Floor", [d], shape, F16)
    m = n("Min", [f, c2hf], shape, F16)
    ii = n("Cast", [m], shape, I64, to=I64)
    return n("Reshape", [ii, shKi], (K,), I64)


idxR = upidx(iK, (1, 1, K, 1))
idxC = upidx(ciK, (1, 1, 1, K))
G1 = n("Gather", [shph, idxR], (1, 1, K, 3), F16, axis=2)
G2 = n("Gather", [G1, idxC], (1, 1, K, K), F16, axis=3)

Nm1 = n("Sub", [Nh, oneh], (1, 1, 1, 1), F16)
r0b = n("Equal", [iK, zeroh], (1, 1, K, 1), BOOL)
rNb = n("Equal", [iK, Nm1], (1, 1, K, 1), BOOL)
rimr = n("Or", [r0b, rNb], (1, 1, K, 1), BOOL)
c0b = n("Equal", [ciK, zeroh], (1, 1, 1, K), BOOL)
cNb = n("Equal", [ciK, Nm1], (1, 1, 1, K), BOOL)
rimc = n("Or", [c0b, cNb], (1, 1, 1, K), BOOL)
rim = n("Or", [rimr, rimc], (1, 1, K, K), BOOL)
rimf = n("Cast", [rim], (1, 1, K, K), F16, to=F16)
inr = n("Cast", [n("Not", [rimr], (1, 1, K, 1), BOOL)], (1, 1, K, 1), F16,
        to=F16)
inc = n("Cast", [n("Not", [rimc], (1, 1, 1, K), BOOL)], (1, 1, 1, K), F16,
        to=F16)
inn = n("Mul", [inr, inc], (1, 1, K, K), F16)
Vi = n("Mul", [n("Mul", [G2, cwh], (1, 1, K, K), F16), inn],
       (1, 1, K, K), F16)
V = n("Max", [Vi, n("Mul", [rimf, twoh], (1, 1, K, K), F16)],
      (1, 1, K, K), F16)

rgb = n("GreaterOrEqual", [iK, Nh], (1, 1, K, 1), BOOL)
rgf = n("Cast", [rgb], (1, 1, K, 1), F16, to=F16)
rg100 = n("Mul", [rgf, c100h], (1, 1, K, 1), F16)
cgb = n("GreaterOrEqual", [ciK, Nh], (1, 1, 1, K), BOOL)
cgf = n("Cast", [cgb], (1, 1, 1, K), F16, to=F16)
cg100 = n("Mul", [cgf, c100h], (1, 1, 1, K), F16)
V1 = n("Add", [V, rg100], (1, 1, K, K), F16)
V2 = n("Add", [V1, cg100], (1, 1, K, K), F16)
eq = n("Equal", [V2, pal], (1, 10, K, K), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task159",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task159_framedzoom.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task159_framedzoom.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task159.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task159_framedzoom.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

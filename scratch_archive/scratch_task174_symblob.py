"""task174: three color blobs on 10x10; output = bbox crop of the
H-mirror-symmetric one. Winner test (verified 266/266, unique): every row's
first moment sits on the bbox centerline: sum|2*rowmom - rowcnt*(c0+c1)|==0.
Crops <= 5x5 (8x8 canvas for margin).

v2 (was 14895 via GridSample): per-channel rowcnt/rowmom (depthwise iota
Conv) sliced to 10 rows; col/row bbox via ReduceMax profiles (already 0/1,
no Min-clip) + ArgMax/select_last. Winner one-hot -> scalars via masked
ReduceSum. Crop = ONE dynamic 3-axis Slice [ch, r0, c0] (the winner channel
is already a 0/1 mask, 256B). V = slice * color + 100 sentinels; Equal
palette at 8x8; bool-Pad free output.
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


K = 8
ax23 = ini([2, 3], np.int64)
ax123 = ini([1, 2, 3], np.int64)
ax3i = ini([3], np.int64)
ax1i = ini([1], np.int64)
Wmom = ini(np.arange(30, dtype=np.float32).reshape(30, 1))
chiota = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
nz10 = ini(np.array([0.0] + [1.0] * 9, np.float32).reshape(1, 10, 1, 1))
chalf = ini([0.5], np.float32)
c2f = ini([2.0])
onef = ini([1.0])
z64 = ini([0], np.int64)
t64 = ini([10], np.int64)
a2 = ini([2], np.int64)
a3 = ini([3], np.int64)
sh1 = ini([1], np.int64)
oneK = ini([1, K, K], np.int64)
iK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
ciK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
c100h = ini([100.0], np.float16)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

rc_f = n("ReduceSum", ["input", ax3i], (1, 10, 30, 1), keepdims=1)
rowcnt = n("Slice", [rc_f, z64, t64, a2], (1, 10, 10, 1))
rm_f = n("MatMul", ["input", Wmom], (1, 10, 30, 1))
rowmom = n("Slice", [rm_f, z64, t64, a2], (1, 10, 10, 1))
cp_f = n("ReduceMax", ["input"], (1, 10, 1, 30), axes=[2], keepdims=1)
colprof = n("Slice", [cp_f, z64, t64, a3], (1, 10, 1, 10))
rpb = n("Greater", [rowcnt, chalf], (1, 10, 10, 1), BOOL)
rowprof = n("Cast", [rpb], (1, 10, 10, 1), to=F32)

c0 = n("ArgMax", [colprof], (1, 10, 1, 1), I64, axis=3, keepdims=1)
c1 = n("ArgMax", [colprof], (1, 10, 1, 1), I64, axis=3, keepdims=1,
       select_last_index=1)
r0 = n("ArgMax", [rowprof], (1, 10, 1, 1), I64, axis=2, keepdims=1)
r1 = n("ArgMax", [rowprof], (1, 10, 1, 1), I64, axis=2, keepdims=1,
       select_last_index=1)
c0f = n("Cast", [c0], (1, 10, 1, 1), to=F32)
c1f = n("Cast", [c1], (1, 10, 1, 1), to=F32)
r0f = n("Cast", [r0], (1, 10, 1, 1), to=F32)
r1f = n("Cast", [r1], (1, 10, 1, 1), to=F32)

cc = n("Add", [c0f, c1f], (1, 10, 1, 1))
m2 = n("Mul", [rowmom, c2f], (1, 10, 10, 1))
pr = n("Mul", [rowcnt, cc], (1, 10, 10, 1))
df = n("Sub", [m2, pr], (1, 10, 10, 1))
ad = n("Abs", [df], (1, 10, 10, 1))
sa = n("ReduceSum", [ad, ax23], (1, 10, 1, 1), keepdims=1)
cnts = n("ReduceSum", ["input", ax23], (1, 10, 1, 1), keepdims=1)
cm = n("Mul", [cnts, nz10], (1, 10, 1, 1))
pres = n("Greater", [cm, chalf], (1, 10, 1, 1), BOOL)
sym = n("Less", [sa, chalf], (1, 10, 1, 1), BOOL)
win = n("And", [sym, pres], (1, 10, 1, 1), BOOL)
wf = n("Cast", [win], (1, 10, 1, 1), to=F32)


def sel(x):
    m = n("Mul", [x, wf], (1, 10, 1, 1))
    return n("ReduceSum", [m, ax1i], (1, 1, 1, 1), keepdims=1)


cw = sel(chiota)
r0w = sel(r0f); c0w = sel(c0f)
r1w = sel(r1f); c1w = sel(c1f)
cwh = n("Cast", [cw], (1, 1, 1, 1), F16, to=F16)


def i1(x):
    return n("Reshape", [n("Cast", [x], (1, 1, 1, 1), I64, to=I64), sh1],
             (1,), I64)


st = n("Concat", [i1(cw), i1(r0w), i1(c0w)], (3,), I64, axis=0)
en = n("Add", [st, oneK], (3,), I64)
sl = n("Slice", ["input", st, en, ax123], (1, 1, K, K))
slh = n("Cast", [sl], (1, 1, K, K), F16, to=F16)
V = n("Mul", [slh, cwh], (1, 1, K, K), F16)

hf = n("Add", [n("Sub", [r1w, r0w], (1, 1, 1, 1)), onef], (1, 1, 1, 1))
wfd = n("Add", [n("Sub", [c1w, c0w], (1, 1, 1, 1)), onef], (1, 1, 1, 1))
hh = n("Cast", [hf], (1, 1, 1, 1), F16, to=F16)
ww = n("Cast", [wfd], (1, 1, 1, 1), F16, to=F16)
rgb = n("GreaterOrEqual", [iK, hh], (1, 1, K, 1), BOOL)
rgf = n("Cast", [rgb], (1, 1, K, 1), F16, to=F16)
rg100 = n("Mul", [rgf, c100h], (1, 1, K, 1), F16)
cgb = n("GreaterOrEqual", [ciK, ww], (1, 1, 1, K), BOOL)
cgf = n("Cast", [cgb], (1, 1, 1, K), F16, to=F16)
cg100 = n("Mul", [cgf, c100h], (1, 1, 1, K), F16)
V1 = n("Add", [V, rg100], (1, 1, K, K), F16)
V2 = n("Add", [V1, cg100], (1, 1, K, K), F16)
eq = n("Equal", [V2, pal], (1, 10, K, K), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task174",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task174_symblob.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task174_symblob.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task174.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task174_symblob.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

"""task036: 30x30 noise (1-2 scattered colors) + one dense blob of another
color; output = the blob's bbox crop (blob color + 0s). Blob = the color
with MINIMUM bbox area. Verified 265/265. Crops <= 5x5.

Per-channel bbox areas from shared profile ArgMaxes; min-select with +1e6
absent penalty; ONE single-channel dynamic Slice (junk-free over-read:
other colors live in other channels); h/w sentinels; Equal at 5x5 + free
bool-Pad.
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


K = 5
ax23 = ini([2, 3], np.int64)
ax123 = ini([1, 2, 3], np.int64)
ax1v = ini([1], np.int64)
chiota = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
nzm = ini(np.array([0] + [1]*9, np.float32).reshape(1, 10, 1, 1))
chalf = ini([0.5]); c1f = ini([1.0]); cbig = ini([1e6])
sh1 = ini([1], np.int64)
ext155 = ini([1, K, K], np.int64)
iKr = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
iKc = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
c100h = ini([100.0], np.float16)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

rprof = n("ReduceMax", ["input"], (1, 10, 30, 1), axes=[3], keepdims=1)
cprof = n("ReduceMax", ["input"], (1, 10, 1, 30), axes=[2], keepdims=1)
counts = n("ReduceSum", ["input", ax23], (1, 10, 1, 1), keepdims=1)
r0 = n("ArgMax", [rprof], (1, 10, 1, 1), I64, axis=2, keepdims=1)
r1 = n("ArgMax", [rprof], (1, 10, 1, 1), I64, axis=2, keepdims=1,
       select_last_index=1)
c0 = n("ArgMax", [cprof], (1, 10, 1, 1), I64, axis=3, keepdims=1)
c1 = n("ArgMax", [cprof], (1, 10, 1, 1), I64, axis=3, keepdims=1,
       select_last_index=1)
r0f = n("Cast", [r0], (1, 10, 1, 1), to=F32)
r1f = n("Cast", [r1], (1, 10, 1, 1), to=F32)
c0f = n("Cast", [c0], (1, 10, 1, 1), to=F32)
c1f_ = n("Cast", [c1], (1, 10, 1, 1), to=F32)
hgt = n("Add", [n("Sub", [r1f, r0f], (1, 10, 1, 1)), c1f], (1, 10, 1, 1))
wdt = n("Add", [n("Sub", [c1f_, c0f], (1, 10, 1, 1)), c1f], (1, 10, 1, 1))
area = n("Mul", [hgt, wdt], (1, 10, 1, 1))
presb = n("Greater", [counts, chalf], (1, 10, 1, 1), BOOL)
presf = n("Cast", [presb], (1, 10, 1, 1), to=F32)
pnz = n("Mul", [presf, nzm], (1, 10, 1, 1))
pen = n("Mul", [n("Sub", [c1f, pnz], (1, 10, 1, 1)), cbig], (1, 10, 1, 1))
score = n("Add", [area, pen], (1, 10, 1, 1))
mn = n("ReduceMin", [score], (1, 1, 1, 1), axes=[1], keepdims=1)
self_ = n("Cast", [n("Equal", [score, mn], (1, 10, 1, 1), BOOL)],
          (1, 10, 1, 1), to=F32)


def pick(x):
    return n("ReduceSum", [n("Mul", [x, self_], (1, 10, 1, 1)), ax1v],
             (1, 1, 1, 1), keepdims=1)


chv = pick(chiota)
br0 = pick(r0f); bc0 = pick(c0f)
bh = pick(hgt); bw = pick(wdt)


def i1(x):
    return n("Reshape", [n("Cast", [x], (1, 1, 1, 1), I64, to=I64), sh1],
             (1,), I64)


st = n("Concat", [i1(chv), i1(br0), i1(bc0)], (3,), I64, axis=0)
en = n("Add", [st, ext155], (3,), I64)
crop = n("Slice", ["input", st, en, ax123], (1, 1, K, K))
croph = n("Cast", [crop], (1, 1, K, K), F16, to=F16)
chh = n("Cast", [chv], (1, 1, 1, 1), F16, to=F16)
V = n("Mul", [croph, chh], (1, 1, K, K), F16)
bhh = n("Cast", [bh], (1, 1, 1, 1), F16, to=F16)
bwh = n("Cast", [bw], (1, 1, 1, 1), F16, to=F16)
rge = n("GreaterOrEqual", [iKr, bhh], (1, 1, K, 1), BOOL)
rgef = n("Cast", [rge], (1, 1, K, 1), F16, to=F16)
r100 = n("Mul", [rgef, c100h], (1, 1, K, 1), F16)
cge = n("GreaterOrEqual", [iKc, bwh], (1, 1, 1, K), BOOL)
cgef = n("Cast", [cge], (1, 1, 1, K), F16, to=F16)
c100c = n("Mul", [cgef, c100h], (1, 1, 1, K), F16)
V1 = n("Add", [V, r100], (1, 1, K, K), F16)
V2 = n("Add", [V1, c100c], (1, 1, K, K), F16)
eq = n("Equal", [V2, pal], (1, 10, K, K), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task036",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task036_findblob.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task036_findblob.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task036.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task036_findblob.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

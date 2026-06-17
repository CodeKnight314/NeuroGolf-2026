"""task288: NxN (3-9); shape at bottom; diagonal rays of the MINORITY
nonzero color go up-left from the top-leftmost nonzero cell and up-right
from the top-rightmost, clipped to the grid. Verified 267/267.

v2 (was 9553): 9x9 crops; broadcast Equal(ciota, computed col) diagonals
replace the (1,1,30,30) diffP/sumP const planes (-1800 params); nonzero
mask of the apex row from the ch0 slice (no Conv, no MatMul row select);
ray mask stays bool end-to-end, bool-Pad to 30x30, free
Where(ray, minority-onehot, input) output.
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


K = 9
ax23 = ini([2, 3], np.int64)
ax123 = ini([1, 2, 3], np.int64)
onef = ini([1.0]); half = ini([0.5]); big = ini([1000.0])
ch0big = ini(np.array([1000.0] + [0.0] * 9, np.float32).reshape(1, 10, 1, 1))
s0c = ini([0, 0, 0], np.int64); e0c = ini([1, K, K], np.int64)
iK = ini(np.arange(K, dtype=np.float32).reshape(1, 1, K, 1))
ciK = ini(np.arange(K, dtype=np.float32).reshape(1, 1, 1, K))
z1 = ini([0], np.int64); e91 = ini([K], np.int64)
ax2i = ini([2], np.int64)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)

# minority nonzero color one-hot
counts = n("ReduceSum", ["input", ax23], (1, 10, 1, 1), keepdims=1)
pres = n("Greater", [counts, half], (1, 10, 1, 1), BOOL)
pf = n("Cast", [pres], (1, 10, 1, 1), to=F32)
pen = n("Mul", [n("Sub", [onef, pf], (1, 10, 1, 1)), big], (1, 10, 1, 1))
m1 = n("Add", [counts, pen], (1, 10, 1, 1))
mcs = n("Add", [m1, ch0big], (1, 10, 1, 1))
mn = n("ReduceMin", [mcs], (1, 1, 1, 1), axes=[1], keepdims=1)
moh = n("Equal", [mcs, mn], (1, 10, 1, 1), BOOL)
mohf = n("Cast", [moh], (1, 10, 1, 1), to=F32)

# grid size (square)
rocc = n("ReduceMax", ["input"], (1, 1, 30, 1), axes=[1, 3], keepdims=1)
Nn = n("ReduceSum", [rocc, ax23], (1, 1, 1, 1), keepdims=1)

# apex row: first row with non-ch0 content
ch09 = n("Slice", ["input", s0c, e0c, ax123], (1, 1, K, K))
rs = n("ReduceSum", ["input", ini([1, 3], np.int64)], (1, 1, 30, 1),
       keepdims=1)
rs9 = n("Slice", [rs, z1, e91, ax2i], (1, 1, K, 1))
c0row = n("ReduceSum", [ch09, ini([3], np.int64)], (1, 1, K, 1), keepdims=1)
nzrow = n("Sub", [rs9, c0row], (1, 1, K, 1))
nzclip = n("Min", [nzrow, onef], (1, 1, K, 1))
t = n("ArgMax", [nzclip], (1, 1, 1, 1), I64, axis=2, keepdims=1)
tf = n("Cast", [t], (1, 1, 1, 1), to=F32)

# nonzero cols of apex row
rsel = n("Equal", [iK, tf], (1, 1, K, 1), BOOL)
rself = n("Cast", [rsel], (1, 1, K, 1), to=F32)
nz9 = n("Mul", [rself, n("Sub", [onef, ch09], (1, 1, K, K))], (1, 1, K, K))
cmk = n("Less", [ciK, Nn], (1, 1, 1, K), BOOL)
cmf = n("Cast", [cmk], (1, 1, 1, K), to=F32)
nzm = n("Mul", [nz9, cmf], (1, 1, K, K))
nzc = n("ReduceMax", [nzm], (1, 1, 1, K), axes=[2], keepdims=1)
cl = n("ArgMax", [nzc], (1, 1, 1, 1), I64, axis=3, keepdims=1)
cr = n("ArgMax", [nzc], (1, 1, 1, 1), I64, axis=3, keepdims=1,
       select_last_index=1)
clf = n("Cast", [cl], (1, 1, 1, 1), to=F32)
crf = n("Cast", [cr], (1, 1, 1, 1), to=F32)

# rays: up-left diag c = cl - (t-r) = r - (t-cl); up-right c = (t+cr) - r
dL = n("Sub", [tf, clf], (1, 1, 1, 1))
dR = n("Add", [tf, crf], (1, 1, 1, 1))
cmL = n("Sub", [iK, dL], (1, 1, K, 1))
cmR = n("Sub", [dR, iK], (1, 1, K, 1))
eqL = n("Equal", [ciK, cmL], (1, 1, K, K), BOOL)
eqR = n("Equal", [ciK, cmR], (1, 1, K, K), BOOL)
bR = n("Less", [cmR, Nn], (1, 1, K, 1), BOOL)
eqRb = n("And", [eqR, bR], (1, 1, K, K), BOOL)
dg = n("Or", [eqL, eqRb], (1, 1, K, K), BOOL)
abv = n("Less", [iK, tf], (1, 1, K, 1), BOOL)
ray9 = n("And", [dg, abv], (1, 1, K, K), BOOL)
ray30 = n("Pad", [ray9, padsb], (1, 1, 30, 30), BOOL)
n("Where", [ray30, mohf, "input"], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task288",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task288_splash.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task288_splash.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task288.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task288_splash.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

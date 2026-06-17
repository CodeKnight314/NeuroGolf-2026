"""task378: walled room (wall = larger-bbox color) with inner shape; diagonal
rays of inner color from all 4 wall-bbox corners pointing outward,
grid-clipped. Verified 267/267; grids 6x6..12x12.

v2 (was 18383): per-channel profiles via ReduceMax (no Min-clip planes),
ray planes built at 12x12 from broadcast Equal(ciota, computed col) AND 1-D
row flags (grid H/W bounds folded into the flags — no 30x30 'ing' plane),
bool Pad (probe-verified) up to 30x30, free Where(ray, inner-onehot, input)
output. No value plane, no Conv, no palette Equal.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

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


ax23 = ini([2, 3], np.int64)
ax1 = ini([1], np.int64)
onef = ini([1.0]); half = ini([0.5]); zerof = ini([0.0])
nzb = ini(np.array([0] + [1] * 9, bool).reshape(1, 10, 1, 1), bool)
i12 = ini(np.arange(12, dtype=np.float32).reshape(1, 1, 12, 1))
ci12 = ini(np.arange(12, dtype=np.float32).reshape(1, 1, 1, 12))
padsb = ini([0, 0, 0, 0, 0, 0, 18, 18], np.int64)

counts = n("ReduceSum", ["input", ax23], (1, 10, 1, 1), keepdims=1)
pres = n("Greater", [counts, half], (1, 10, 1, 1), BOOL)
pnz = n("And", [pres, nzb], (1, 10, 1, 1), BOOL)
pnzf = n("Cast", [pnz], (1, 10, 1, 1), to=F32)

rprof = n("ReduceMax", ["input"], (1, 10, 30, 1), axes=[3], keepdims=1)
cprof = n("ReduceMax", ["input"], (1, 10, 1, 30), axes=[2], keepdims=1)
fR = n("ArgMax", [rprof], (1, 10, 1, 1), I64, axis=2, keepdims=1)
lR = n("ArgMax", [rprof], (1, 10, 1, 1), I64, axis=2, keepdims=1,
       select_last_index=1)
fC = n("ArgMax", [cprof], (1, 10, 1, 1), I64, axis=3, keepdims=1)
lC = n("ArgMax", [cprof], (1, 10, 1, 1), I64, axis=3, keepdims=1,
       select_last_index=1)
fRf = n("Cast", [fR], (1, 10, 1, 1), to=F32)
lRf = n("Cast", [lR], (1, 10, 1, 1), to=F32)
fCf = n("Cast", [fC], (1, 10, 1, 1), to=F32)
lCf = n("Cast", [lC], (1, 10, 1, 1), to=F32)
h1 = n("Add", [n("Sub", [lRf, fRf], (1, 10, 1, 1)), onef], (1, 10, 1, 1))
w1 = n("Add", [n("Sub", [lCf, fCf], (1, 10, 1, 1)), onef], (1, 10, 1, 1))
area = n("Mul", [h1, w1], (1, 10, 1, 1))
am = n("Mul", [area, pnzf], (1, 10, 1, 1))
amax = n("ReduceMax", [am], (1, 1, 1, 1), axes=[1], keepdims=1)
weq = n("Equal", [am, amax], (1, 10, 1, 1), BOOL)
wall1h = n("And", [weq, pnz], (1, 10, 1, 1), BOOL)
wallf = n("Cast", [wall1h], (1, 10, 1, 1), to=F32)
inner1h = n("And", [pnz, n("Not", [wall1h], (1, 10, 1, 1), BOOL)],
            (1, 10, 1, 1), BOOL)
innerf = n("Cast", [inner1h], (1, 10, 1, 1), to=F32)

sc = {}
for nm, src in (("r0", fRf), ("r1", lRf), ("c0", fCf), ("c1", lCf)):
    m = n("Mul", [src, wallf], (1, 10, 1, 1))
    sc[nm] = n("ReduceSum", [m, ax1], (1, 1, 1, 1), keepdims=1)

# grid dims (profiles are 0/1 so plain ReduceSum of the all-channel max)
rocc = n("ReduceMax", ["input"], (1, 1, 30, 1), axes=[1, 3], keepdims=1)
cocc = n("ReduceMax", ["input"], (1, 1, 1, 30), axes=[1, 2], keepdims=1)
Hn = n("ReduceSum", [rocc, ax23], (1, 1, 1, 1), keepdims=1)
Wn = n("ReduceSum", [cocc, ax23], (1, 1, 1, 1), keepdims=1)


def ray(cr, cc, down, right):
    if down == right:
        D = n("Sub", [cr, cc], (1, 1, 1, 1))
        cm = n("Sub", [i12, D], (1, 1, 12, 1))
    else:
        A = n("Add", [cr, cc], (1, 1, 1, 1))
        cm = n("Sub", [A, i12], (1, 1, 12, 1))
    if down:
        f1 = n("Greater", [i12, cr], (1, 1, 12, 1), BOOL)
        f1 = n("And", [f1, n("Less", [i12, Hn], (1, 1, 12, 1), BOOL)],
               (1, 1, 12, 1), BOOL)
    else:
        f1 = n("Less", [i12, cr], (1, 1, 12, 1), BOOL)
    if right:
        f2 = n("Less", [cm, Wn], (1, 1, 12, 1), BOOL)
    else:
        f2 = n("GreaterOrEqual", [cm, zerof], (1, 1, 12, 1), BOOL)
    fl = n("And", [f1, f2], (1, 1, 12, 1), BOOL)
    eq = n("Equal", [ci12, cm], (1, 1, 12, 12), BOOL)
    return n("And", [eq, fl], (1, 1, 12, 12), BOOL)


pTL = ray(sc["r0"], sc["c0"], False, False)
pTR = ray(sc["r0"], sc["c1"], False, True)
pBL = ray(sc["r1"], sc["c0"], True, False)
pBR = ray(sc["r1"], sc["c1"], True, True)
r12 = n("Or", [n("Or", [pTL, pTR], (1, 1, 12, 12), BOOL),
               n("Or", [pBL, pBR], (1, 1, 12, 12), BOOL)],
        (1, 1, 12, 12), BOOL)
ray30 = n("Pad", [r12, padsb], (1, 1, 30, 30), BOOL)
n("Where", [ray30, innerf, "input"], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task378",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task378_rays.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task378_rays.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task378.json"))
    bad = tot = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task378_rays.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

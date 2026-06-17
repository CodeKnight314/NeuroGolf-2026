"""task301: each row holds one single-color run; output = rows sorted by
run length (longest at bottom), right-aligned. Verified 266/266 numpy
(tiebreak: equal lengths keep original order). Grids <= 12x12.

Rank without sort: rank_r = sum_s [len_s > len_r OR (len_s == len_r AND
s > r)] via broadcast Greater/Equal + computed strict-upper mask — total
order, unique target rows t = H-1-rank. Scatter = one-hot P = Equal(iota,
t^T) (1,1,12,12) and ONE f16 MatMul(P, right-aligned rows). Right-align:
C >= W - len broadcast GE times row color. Out-of-grid rows rank below all
content rows -> t < 0 -> no P match (auto-dropped). 100 sentinels also
cover the C >= W spill of the GE mask. Equal palette; bool-Pad free output.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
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
ax3 = ini([3], np.int64)
vals10 = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
sK = ini([0, 0], np.int64); eK = ini([K, K], np.int64)
iK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
ciK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
chalf = ini([0.5], np.float16)
oneh = ini([1.0], np.float16)
c100h = ini([100.0], np.float16)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)
perm = [0, 1, 3, 2]

EK = ini(np.eye(K, 30, dtype=np.float32))
chio32 = ini(np.arange(10, dtype=np.float32))
onef32 = ini([1.0])
IV12 = n("Einsum", [EK, "input", EK, chio32, onef32], (1, 1, K, K),
         equation="ih,bchw,jw,c,x->bxij")
IVh = n("Cast", [IV12], (1, 1, K, K), F16, to=F16)
ob = n("Greater", [IVh, chalf], (1, 1, K, K), BOOL)
of = n("Cast", [ob], (1, 1, K, K), F16, to=F16)
L = n("ReduceSum", [of, ax3], (1, 1, K, 1), F16, keepdims=1)
Crow = n("ReduceMax", [IVh], (1, 1, K, 1), F16, axes=[3], keepdims=1)
LT = n("Transpose", [L], (1, 1, 1, K), F16, perm=perm)

gt = n("Greater", [LT, L], (1, 1, K, K), BOOL)
eqL = n("Equal", [LT, L], (1, 1, K, K), BOOL)
sgt = n("Greater", [ciK, iK], (1, 1, K, K), BOOL)
tie = n("And", [eqL, sgt], (1, 1, K, K), BOOL)
cb = n("Or", [gt, tie], (1, 1, K, K), BOOL)
cf = n("Cast", [cb], (1, 1, K, K), F16, to=F16)
rank = n("ReduceSum", [cf, ax3], (1, 1, K, 1), F16, keepdims=1)

rocc = n("ReduceMax", ["input"], (1, 1, 30, 1), axes=[1, 3], keepdims=1)
cocc = n("ReduceMax", ["input"], (1, 1, 1, 30), axes=[1, 2], keepdims=1)
Hn = n("ReduceSum", [rocc, ax23], (1, 1, 1, 1), keepdims=1)
Wn = n("ReduceSum", [cocc, ax23], (1, 1, 1, 1), keepdims=1)
Hh = n("Cast", [Hn], (1, 1, 1, 1), F16, to=F16)
Wh = n("Cast", [Wn], (1, 1, 1, 1), F16, to=F16)
Hm1 = n("Sub", [Hh, oneh], (1, 1, 1, 1), F16)
t_ = n("Sub", [Hm1, rank], (1, 1, K, 1), F16)
tT = n("Transpose", [t_], (1, 1, 1, K), F16, perm=perm)
Pb = n("Equal", [iK, tT], (1, 1, K, K), BOOL)
Pf = n("Cast", [Pb], (1, 1, K, K), F16, to=F16)

thr = n("Sub", [Wh, L], (1, 1, K, 1), F16)
geb = n("GreaterOrEqual", [ciK, thr], (1, 1, K, K), BOOL)
gef = n("Cast", [geb], (1, 1, K, K), F16, to=F16)
rowV = n("Mul", [gef, Crow], (1, 1, K, K), F16)
V = n("MatMul", [Pf, rowV], (1, 1, K, K), F16)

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
    nodes, "task301",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task301_rowsort.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task301_rowsort.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task301.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task301_rowsort.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

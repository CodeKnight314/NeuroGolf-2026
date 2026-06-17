"""task055 v3: 3x3 lattice band colors (11534 -> ~4.7K).
Band-spread einsum with the LINES as a 4th band: colorgrid C (4,4)
covers blocks AND lines, so no Where chain at all. All colors +1 and
palette arange(1..10): out-of-grid cells get einsum 0 which matches no
channel — no NaN plane, no in-grid mask. Single (30,30) intermediate.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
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


e8 = ini(np.eye(10, dtype=np.float32)[8])
chalf = ini([0.5])
iB = ini(np.arange(3, dtype=np.float32).reshape(3, 1))
C4 = np.array([
    [0, 2, 0, 8],
    [4, 6, 3, 8],
    [0, 1, 0, 8],
    [8, 8, 8, 8],
], np.float16) + 1
C4h = ini(C4, np.float16)
pal1 = ini((np.arange(10) + 1).astype(np.float16).reshape(1, 10, 1, 1),
           np.float16)
ax0 = ini([0], np.int64)
sh130 = ini([1, 30], np.int64)

occr = n("Einsum", ["input"], (30,), equation="bchw->h")
occc = n("Einsum", ["input"], (30,), equation="bchw->w")
rocb = n("Greater", [occr, chalf], (30,), BOOL)
cocb = n("Greater", [occc, chalf], (30,), BOOL)
rocf = n("Cast", [rocb], (30,), to=F32)
cocf = n("Cast", [cocb], (30,), to=F32)
Hs = n("ReduceSum", [rocf, ax0], (1,), keepdims=1)
Ws = n("ReduceSum", [cocf, ax0], (1,), keepdims=1)
r8 = n("Einsum", ["input", e8], (30,), equation="bchw,c->h")
c8 = n("Einsum", ["input", e8], (30,), equation="bchw,c->w")
lrb = n("Equal", [r8, Ws], (30,), BOOL)
lcb = n("Equal", [c8, Hs], (30,), BOOL)


def bandmat(lb, ocb):
    """(4,30) f16: rows 0-2 band membership (non-line, occ), row 3 lines"""
    lf = n("Cast", [lb], (30,), to=F32)
    bnd = n("CumSum", [lf, ax0], (30,))
    bnd13 = n("Reshape", [bnd, sh130], (1, 30))
    e1 = n("Equal", [bnd13, iB], (3, 30), BOOL)
    nlocc = n("And", [n("Not", [lb], (30,), BOOL), ocb], (30,), BOOL)
    Mb = n("And", [e1, nlocc], (3, 30), BOOL)
    l13 = n("Reshape", [lb, sh130], (1, 30), BOOL)
    Rb = n("Concat", [Mb, l13], (4, 30), BOOL, axis=0)
    return n("Cast", [Rb], (4, 30), F16, to=F16)


RBf = bandmat(lrb, rocb)
CBf = bandmat(lcb, cocb)
V = n("Einsum", [C4h, RBf, CBf], (30, 30), F16, equation="ba,bi,aj->ij")
n("Equal", [V, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task055",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task055_bands.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task055_bands.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task055.json"))
    bad = tot = skipped = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            gi = np.array(ex["input"])
            if max(gi.shape) > 30:
                skipped += 1
                continue
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}, skipped {skipped}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task055_bands.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

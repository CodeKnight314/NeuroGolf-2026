"""task175: 21x21 diagonal band pattern with 0-holes; output = the pure
pattern (holes filled). Formula (verified 266/266): with m = min(r,c),
d = |r-c|, j = floor(d/(m+2)): cell = S on the diagonal, else
((S-2+j) mod M)+1, where S = diagonal color (max over unholed diag cells),
M = max color in grid. j <= 14 is a pure function of (r,c) -> constant
int64 index table; colors = computed 15-entry LUT + one Gather.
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


vals10 = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
eyeh = ini(np.eye(30, dtype=np.float16).reshape(1, 1, 30, 30), np.float16)
eyeb = ini(np.eye(30, dtype=bool).reshape(1, 1, 30, 30), bool)
r_ = np.arange(30)[:, None]; c_ = np.arange(30)[None, :]
jconst = (np.abs(r_ - c_) // (np.minimum(r_, c_) + 2)).astype(np.int64)
jIdx = ini(jconst, np.int64)
sent = 100.0 * ((np.arange(30)[:, None] > 20) | (np.arange(30)[None, :] > 20))
sent2d = ini(sent.reshape(1, 1, 30, 30), np.float16)
jiota = ini(np.arange(15, dtype=np.float16).reshape(1, 1, 1, 15), np.float16)
c2h = ini([2.0], np.float16); c1h = ini([1.0], np.float16)
shp15 = ini([15], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

IV = n("Conv", ["input", vals10], (1, 1, 30, 30))
IVh = n("Cast", [IV], (1, 1, 30, 30), F16, to=F16)
dg = n("Mul", [IVh, eyeh], (1, 1, 30, 30), F16)
S = n("ReduceMax", [dg], (1, 1, 1, 1), F16, axes=[2, 3], keepdims=1)
M = n("ReduceMax", [IVh], (1, 1, 1, 1), F16, axes=[2, 3], keepdims=1)
Sm2 = n("Sub", [S, c2h], (1, 1, 1, 1), F16)
t = n("Add", [jiota, Sm2], (1, 1, 1, 15), F16)
q = n("Div", [t, M], (1, 1, 1, 15), F16)
f = n("Floor", [q], (1, 1, 1, 15), F16)
fm = n("Mul", [f, M], (1, 1, 1, 15), F16)
w = n("Sub", [t, fm], (1, 1, 1, 15), F16)
col = n("Add", [w, c1h], (1, 1, 1, 15), F16)
tbl = n("Reshape", [col, shp15], (15,), F16)
G = n("Gather", [tbl, jIdx], (30, 30), F16, axis=0)
V1 = n("Where", [eyeb, S, G], (1, 1, 30, 30), F16)
V2 = n("Add", [V1, sent2d], (1, 1, 30, 30), F16)
n("Equal", [V2, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task175",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task175_bands.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task175_bands.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task175.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task175_bands.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

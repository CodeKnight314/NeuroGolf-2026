"""task353: one 3-cell and one 4-cell; the 4 stays, the 3 takes one chebyshev
step toward the 4: new = (r3+sign(r4-r3), c3+sign(c4-c3)). Verified 271/271
numpy; min cheb distance 2 so the landing cell is always bg.

Coords: Conv(input, row-sum kernel (2,10,1,30)) -> (1,2,30,1) profile for
ch3/ch4, ArgMax axis=2 -> int64 rows; same transposed for cols. All arithmetic
stays int64 (Sign/Sub/Add). Free finish: ScatterND(input, idx(4,4), upd) named
output — clear ch3@old, set ch0@old, set ch3@new, clear ch0@new.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

I64 = TP.INT64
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


wr = np.zeros((2, 10, 1, 30), np.float32)
wr[0, 3] = 1; wr[1, 4] = 1
Wr = ini(wr)
wc = np.zeros((2, 10, 30, 1), np.float32)
wc[0, 3] = 1; wc[1, 4] = 1
Wc = ini(wc)
s0 = ini([0], np.int64); s1 = ini([1], np.int64); s2 = ini([2], np.int64)
ax1 = ini([1], np.int64)
z3 = ini([[0, 0], [0, 0], [0, 3], [0, 3]], np.int64)
shp41 = ini([4, 1], np.int64)
upd = ini([1.0, 0.0, 0.0, 1.0])

rprof = n("Conv", ["input", Wr], (1, 2, 30, 1))
cprof = n("Conv", ["input", Wc], (1, 2, 1, 30))
argr = n("ArgMax", [rprof], (1, 2, 1, 1), I64, axis=2, keepdims=1)
argc = n("ArgMax", [cprof], (1, 2, 1, 1), I64, axis=3, keepdims=1)
r3 = n("Slice", [argr, s0, s1, ax1], (1, 1, 1, 1), I64)
r4 = n("Slice", [argr, s1, s2, ax1], (1, 1, 1, 1), I64)
c3 = n("Slice", [argc, s0, s1, ax1], (1, 1, 1, 1), I64)
c4 = n("Slice", [argc, s1, s2, ax1], (1, 1, 1, 1), I64)
dr = n("Sub", [r4, r3], (1, 1, 1, 1), I64)
sr = n("Sign", [dr], (1, 1, 1, 1), I64)
nr = n("Add", [r3, sr], (1, 1, 1, 1), I64)
dc = n("Sub", [c4, c3], (1, 1, 1, 1), I64)
sc = n("Sign", [dc], (1, 1, 1, 1), I64)
nc = n("Add", [c3, sc], (1, 1, 1, 1), I64)
# rows of idx: [0,0,r3,c3]->1, [0,0,nr,nc]->0, [0,3,r3,c3]->0, [0,3,nr,nc]->1
colR4 = n("Concat", [r3, nr, r3, nr], (4, 1, 1, 1), I64, axis=0)
colC4 = n("Concat", [c3, nc, c3, nc], (4, 1, 1, 1), I64, axis=0)
colR = n("Reshape", [colR4, shp41], (4, 1), I64)
colC = n("Reshape", [colC4, shp41], (4, 1), I64)
idx = n("Concat", [z3, colR, colC], (4, 4), I64, axis=1)
n("ScatterND", ["input", idx, upd], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task353",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task353_step.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task353_step.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task353.json"))
    bad = tot = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task353_step.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

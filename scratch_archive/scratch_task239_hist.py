"""task239: color-count histogram. Output H=maxcount, W=#colors; column j =
j-th most frequent color, bar height = its count, top-aligned. No zeros, no
count ties in data (asc-color tiebreak built anyway).

rank[ch] = #(count_d > count_ch) + #(tie & d<ch). Bars via one f16 MatMul:
A (1,30,12) = [r<count_ch | r>=maxc | ones], B (1,12,30) =
[val*eqrank | 100s | 100*(j>=ncol)]; v=A@B; Equal(v, palette) -> bool output.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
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
ax3 = ini([3], np.int64)
ax1 = ini([1], np.int64)
half = ini([0.5])
sh10b = ini([1, 1, 1, 10], np.int64)
ltri = ini(np.tril(np.ones((10, 10)), -1).astype(bool).reshape(1, 10, 1, 10), bool)
sh101 = ini([1, 10, 1], np.int64)
sh110 = ini([1, 1, 10], np.int64)
riota3 = ini(np.arange(30, dtype=np.float32).reshape(1, 30, 1))
jiotaB = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 30))
vals16 = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1), np.float16)
ones301 = ini(np.ones((1, 30, 1), np.float16), np.float16)
c100row = ini(np.full((1, 1, 30), 100, np.float16), np.float16)
c100 = ini([100.0], np.float16)
palx = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

counts = n("ReduceSum", ["input", ax23], (1, 10, 1, 1))
cB = n("Reshape", [counts, sh10b], (1, 1, 1, 10))
gt = n("Greater", [cB, counts], (1, 10, 1, 10), TP.BOOL)
gtf = n("Cast", [gt], (1, 10, 1, 10), to=TP.FLOAT)
eqc = n("Equal", [cB, counts], (1, 10, 1, 10), TP.BOOL)
tie = n("And", [eqc, ltri], (1, 10, 1, 10), TP.BOOL)
tief = n("Cast", [tie], (1, 10, 1, 10), to=TP.FLOAT)
r1 = n("ReduceSum", [gtf, ax3], (1, 10, 1, 1))
r2 = n("ReduceSum", [tief, ax3], (1, 10, 1, 1))
rank = n("Add", [r1, r2], (1, 10, 1, 1))

cT = n("Reshape", [counts, sh110], (1, 1, 10))
lt = n("Less", [riota3, cT], (1, 30, 10), TP.BOOL)
ltf = n("Cast", [lt], (1, 30, 10), F16, to=F16)
maxc = n("ReduceMax", [counts], (1, 1, 1, 1), axes=[1], keepdims=1)
maxc3 = n("Reshape", [maxc, ini([1, 1, 1], np.int64)], (1, 1, 1))
geA = n("GreaterOrEqual", [riota3, maxc3], (1, 30, 1), TP.BOOL)
geAf = n("Cast", [geA], (1, 30, 1), F16, to=F16)
A = n("Concat", [ltf, geAf, ones301], (1, 30, 12), F16, axis=2)

pres = n("Greater", [counts, half], (1, 10, 1, 1), TP.BOOL)
presf = n("Cast", [pres], (1, 10, 1, 1), to=TP.FLOAT)
ncol = n("ReduceSum", [presf, ax1], (1, 1, 1, 1))
ncol3 = n("Reshape", [ncol, ini([1, 1, 1], np.int64)], (1, 1, 1))
rank3 = n("Reshape", [rank, sh101], (1, 10, 1))
eqr = n("Equal", [jiotaB, rank3], (1, 10, 30), TP.BOOL)
eqrf = n("Cast", [eqr], (1, 10, 30), F16, to=F16)
valeq = n("Mul", [eqrf, vals16], (1, 10, 30), F16)
geB = n("GreaterOrEqual", [jiotaB, ncol3], (1, 1, 30), TP.BOOL)
geBf = n("Cast", [geB], (1, 1, 30), F16, to=F16)
geB100 = n("Mul", [geBf, c100], (1, 1, 30), F16)
B = n("Concat", [valeq, c100row, geB100], (1, 12, 30), F16, axis=1)

v = n("MatMul", [A, B], (1, 30, 30), F16)
n("Equal", [v, palx], (1, 10, 30, 30), TP.BOOL, out="output")

graph = H.make_graph(
    nodes, "task239",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task239_hist.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task239_hist.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task239.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task239_hist.onnx"), t, run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

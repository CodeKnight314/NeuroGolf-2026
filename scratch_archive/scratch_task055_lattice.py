"""task055: two horizontal + two vertical 8-lines partition the grid 3x3;
center bands get fixed colors (top-mid 2, left-mid 4, center 6, right-mid 3,
bottom-mid 1), corners 0, lines stay 8. Verified 263/263 evaluable (2
examples exceed 30 rows -> grader-skipped).

Fully 1-D: line rows/cols via ch8 row/col-sum Conv reads == W/H; band
vectors and ALL sentinels folded into four 1-D value vectors; the only 2-D
work is a 4-Where chain at 30x30 feeding the free Equal:
  V0 = Where(cmid, rv021s, rsent)        rv021s = 2/0/1 by band +100 r>=H
  V1 = Where(rmid, c463s, V0)            c463s = 4/6/3 +100 c>=W
  V2 = Where(rline, 8+colsent-vec, V1)   sentinels survive line overrides
  V3 = Where(cline, 8+rowsent-vec, V2)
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


K = 30
ax23 = ini([2, 3], np.int64)
W8r = np.zeros((1, 10, 1, 30), np.float32); W8r[0, 8, 0, :] = 1
W8c = np.zeros((1, 10, 30, 1), np.float32); W8c[0, 8, :, 0] = 1
W8ri = ini(W8r); W8ci = ini(W8c)
iKr = ini(np.arange(K, dtype=np.float32).reshape(1, 1, K, 1))
iKc = ini(np.arange(K, dtype=np.float32).reshape(1, 1, 1, K))
iKrh = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
iKch = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
chalf = ini([0.5])
c1f = ini([1.0])
zeroh = ini([0.0], np.float16)
oneh = ini([1.0], np.float16); twoh = ini([2.0], np.float16)
c3h = ini([3.0], np.float16); c4h = ini([4.0], np.float16)
c6h = ini([6.0], np.float16); c8h = ini([8.0], np.float16)
c100h = ini([100.0], np.float16)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

rocc = n("ReduceMax", ["input"], (1, 1, 30, 1), axes=[1, 3], keepdims=1)
cocc = n("ReduceMax", ["input"], (1, 1, 1, 30), axes=[1, 2], keepdims=1)
Hf = n("ReduceSum", [rocc, ax23], (1, 1, 1, 1), keepdims=1)
Wf = n("ReduceSum", [cocc, ax23], (1, 1, 1, 1), keepdims=1)
Hh = n("Cast", [Hf], (1, 1, 1, 1), F16, to=F16)
Wh = n("Cast", [Wf], (1, 1, 1, 1), F16, to=F16)

rs8 = n("Conv", ["input", W8ri], (1, 1, 30, 1))
cs8 = n("Conv", ["input", W8ci], (1, 1, 1, 30))
rlb = n("Equal", [rs8, Wf], (1, 1, 30, 1), BOOL)
clb = n("Equal", [cs8, Hf], (1, 1, 1, 30), BOOL)
rlf = n("Cast", [rlb], (1, 1, 30, 1), to=F32)
clf = n("Cast", [clb], (1, 1, 1, 30), to=F32)
ra = n("Cast", [n("ArgMax", [rlf], (1, 1, 1, 1), I64, axis=2, keepdims=1)],
       (1, 1, 1, 1), F16, to=F16)
rb = n("Cast", [n("ArgMax", [rlf], (1, 1, 1, 1), I64, axis=2, keepdims=1,
                  select_last_index=1)], (1, 1, 1, 1), F16, to=F16)
ca = n("Cast", [n("ArgMax", [clf], (1, 1, 1, 1), I64, axis=3, keepdims=1)],
       (1, 1, 1, 1), F16, to=F16)
cb = n("Cast", [n("ArgMax", [clf], (1, 1, 1, 1), I64, axis=3, keepdims=1,
                  select_last_index=1)], (1, 1, 1, 1), F16, to=F16)

# band bools (1-D, f16 iotas)
rtop = n("Less", [iKrh, ra], (1, 1, K, 1), BOOL)
rbot = n("Greater", [iKrh, rb], (1, 1, K, 1), BOOL)
rmid = n("And", [n("Greater", [iKrh, ra], (1, 1, K, 1), BOOL),
                 n("Less", [iKrh, rb], (1, 1, K, 1), BOOL)],
         (1, 1, K, 1), BOOL)
cleft = n("Less", [iKch, ca], (1, 1, 1, K), BOOL)
cright = n("Greater", [iKch, cb], (1, 1, 1, K), BOOL)
cmid = n("And", [n("Greater", [iKch, ca], (1, 1, 1, K), BOOL),
                 n("Less", [iKch, cb], (1, 1, 1, K), BOOL)],
        (1, 1, 1, K), BOOL)

rgeH = n("GreaterOrEqual", [iKrh, Hh], (1, 1, K, 1), BOOL)
cgeW = n("GreaterOrEqual", [iKch, Wh], (1, 1, 1, K), BOOL)
rsent = n("Mul", [n("Cast", [rgeH], (1, 1, K, 1), F16, to=F16), c100h],
          (1, 1, K, 1), F16)
csent = n("Mul", [n("Cast", [cgeW], (1, 1, 1, K), F16, to=F16), c100h],
          (1, 1, 1, K), F16)

# 1-D value vectors with sentinels folded in
rv0 = n("Where", [rtop, twoh, zeroh], (1, 1, K, 1), F16)
rv1 = n("Where", [rbot, oneh, rv0], (1, 1, K, 1), F16)
rv021s = n("Add", [rv1, rsent], (1, 1, K, 1), F16)
cv0 = n("Where", [cleft, c4h, c6h], (1, 1, 1, K), F16)
cv1 = n("Where", [cright, c3h, cv0], (1, 1, 1, K), F16)
l8r = n("Add", [rsent, c8h], (1, 1, K, 1), F16)

V0 = n("Where", [cmid, rv021s, rsent], (1, 1, K, K), F16)
V1 = n("Where", [rmid, cv1, V0], (1, 1, K, K), F16)
V2 = n("Where", [rlb, c8h, V1], (1, 1, K, K), F16)
V3 = n("Where", [clb, l8r, V2], (1, 1, K, K), F16)
V4 = n("Add", [V3, csent], (1, 1, K, K), F16)
n("Equal", [V4, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task055",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task055_lattice.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task055_lattice.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task055.json"))
    bad = tot_ = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            gg = np.array(ex["input"])
            if max(gg.shape) > 30:
                continue
            tot_ += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot_-bad}/{tot_}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task055_lattice.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

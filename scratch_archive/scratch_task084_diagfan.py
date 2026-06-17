"""task084: NxN (3..21), first column all color C; output = col0 kept (C),
bottom row 4s, anti-diagonal (c == N-1-r) 2s; precedence col0 > bottom >
diag. Verified 175/175.

All structure 1-D except the diag Equal and the Where chain at 21x21.
C = 40B static Slice read at (0,0). +100 sentinels; Pad(value=100);
free Equal.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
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


K = 21
s000 = ini([0, 0, 0], np.int64); e111 = ini([10, 1, 1], np.int64)
ax123 = ini([1, 2, 3], np.int64)
ax1v = ini([1], np.int64)
chiota = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
ax23 = ini([2, 3], np.int64)
iKr = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
iKc = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
oneh = ini([1.0], np.float16)
twoh = ini([2.0], np.float16)
fourh = ini([4.0], np.float16)
zeroh = ini([0.0], np.float16)
c100h = ini([100.0], np.float16)
padsf = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
c100s = ini(np.float16(100.0), np.float16)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

c00 = n("Slice", ["input", s000, e111, ax123], (1, 10, 1, 1))
Cf = n("ReduceSum", [n("Mul", [c00, chiota], (1, 10, 1, 1)), ax1v],
       (1, 1, 1, 1), keepdims=1)
Ch = n("Cast", [Cf], (1, 1, 1, 1), F16, to=F16)

rocc = n("ReduceMax", ["input"], (1, 1, 30, 1), axes=[1, 3], keepdims=1)
Nf = n("ReduceSum", [rocc, ax23], (1, 1, 1, 1), keepdims=1)
Nh = n("Cast", [Nf], (1, 1, 1, 1), F16, to=F16)
N1h = n("Sub", [Nh, oneh], (1, 1, 1, 1), F16)

rrev = n("Sub", [N1h, iKr], (1, 1, K, 1), F16)
diagb = n("Equal", [iKc, rrev], (1, 1, K, K), BOOL)
botb = n("Equal", [iKr, N1h], (1, 1, K, 1), BOOL)
col0b = n("Equal", [iKc, zeroh], (1, 1, 1, K), BOOL)
V0 = n("Where", [diagb, twoh, zeroh], (1, 1, K, K), F16)
V1 = n("Where", [botb, fourh, V0], (1, 1, K, K), F16)
V2 = n("Where", [col0b, Ch, V1], (1, 1, K, K), F16)
rge = n("GreaterOrEqual", [iKr, Nh], (1, 1, K, 1), BOOL)
rgef = n("Cast", [rge], (1, 1, K, 1), F16, to=F16)
r100 = n("Mul", [rgef, c100h], (1, 1, K, 1), F16)
cge = n("GreaterOrEqual", [iKc, Nh], (1, 1, 1, K), BOOL)
cgef = n("Cast", [cge], (1, 1, 1, K), F16, to=F16)
c100c = n("Mul", [cgef, c100h], (1, 1, 1, K), F16)
V3 = n("Add", [V2, r100], (1, 1, K, K), F16)
V4 = n("Add", [V3, c100c], (1, 1, K, K), F16)
V30 = n("Pad", [V4, padsf, c100s], (1, 1, 30, 30), F16)
n("Equal", [V30, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task084",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task084_diagfan.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task084_diagfan.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task084.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task084_diagfan.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

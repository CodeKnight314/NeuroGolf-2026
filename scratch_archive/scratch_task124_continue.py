"""task124: continue the periodic row pattern down to 10 rows.
out[r] = shift(out[r-p], s); (p,s) detected via Conv(input,input)
autocorrelation counts == (H-p)*(10-|s|) overlap; first valid in priority
order (p asc, s in [0,1,2,-1,-2]). Apply via GridSample nearest with computed
grid; OOB columns redirect to guaranteed-bg cell (0,9) so ch0 stays one-hot.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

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


prio = np.zeros((1, 1, 5, 5), np.float32)
for p in range(1, 5):
    for rank, s in enumerate([0, 1, 2, -1, -2]):
        prio[0, 0, p, s + 2] = 100 - p * 10 - rank
ax13 = ini([1, 3], np.int64)
ax2 = ini([2], np.int64)
half = ini([0.5])
dyi = ini(np.arange(5, dtype=np.float32).reshape(1, 1, 5, 1))
wxi = ini(np.array([8, 9, 10, 9, 8], np.float32).reshape(1, 1, 1, 5))
prioi = ini(prio)
sh25 = ini([25], np.int64)
ptab = ini([i // 5 for i in range(25)])
stab = ini([i % 5 - 2 for i in range(25)])
riota = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
cion = ini(((np.arange(10) - 14.5) / 14.5).astype(np.float32).reshape(1, 1, 10, 1))
onef = ini([1.0])
zerof = ini([0.0])
inv145 = ini([1.0 / 14.5])
negone = ini([-1.0])
rthr = ini([(9.5 - 14.5) / 14.5])
x9n = ini([(9.0 - 14.5) / 14.5])
shexp = ini([1, 10, 10, 1], np.int64)
padsP = ini([0, 0, 0, 0, 0, 0, 20, 20], np.int64)

corr = n("Conv", ["input", "input"], (1, 1, 5, 5), pads=[0, 2, 4, 2])
rowsum = n("ReduceSum", ["input", ax13], (1, 1, 30, 1))
rowp = n("Greater", [rowsum, half], (1, 1, 30, 1), TP.BOOL)
rowpf = n("Cast", [rowp], (1, 1, 30, 1), to=TP.FLOAT)
Hn = n("ReduceSum", [rowpf, ax2], (1, 1, 1, 1))
hmp = n("Sub", [Hn, dyi], (1, 1, 5, 1))
ov = n("Mul", [hmp, wxi], (1, 1, 5, 5))
valid = n("Equal", [corr, ov], (1, 1, 5, 5), TP.BOOL)
validf = n("Cast", [valid], (1, 1, 5, 5), to=TP.FLOAT)
score = n("Mul", [validf, prioi], (1, 1, 5, 5))
flat = n("Reshape", [score, sh25], (25,))
sel = n("ArgMax", [flat], (1,), TP.INT64, axis=0, keepdims=1)
p_sel = n("Gather", [ptab, sel], (1,), axis=0)
s_sel = n("Gather", [stab, sel], (1,), axis=0)

a = n("Sub", [riota, Hn], (1, 10, 1, 1))
b = n("Add", [a, onef], (1, 10, 1, 1))
c = n("Div", [b, p_sel], (1, 10, 1, 1))
d = n("Ceil", [c], (1, 10, 1, 1))
k = n("Max", [d, zerof], (1, 10, 1, 1))
t = n("Mul", [k, s_sel], (1, 10, 1, 1))
kp = n("Mul", [k, p_sel], (1, 10, 1, 1))
rp = n("Sub", [riota, kp], (1, 10, 1, 1))
tn = n("Mul", [t, inv145], (1, 10, 1, 1))
rpm = n("Mul", [rp, inv145], (1, 10, 1, 1))
rpn = n("Sub", [rpm, onef], (1, 10, 1, 1))

xsn = n("Sub", [cion, tn], (1, 10, 10, 1))
b1 = n("Less", [xsn, negone], (1, 10, 10, 1), TP.BOOL)
b2 = n("Greater", [xsn, rthr], (1, 10, 10, 1), TP.BOOL)
bad = n("Or", [b1, b2], (1, 10, 10, 1), TP.BOOL)
xfix = n("Where", [bad, x9n, xsn], (1, 10, 10, 1))
yexp = n("Expand", [rpn, shexp], (1, 10, 10, 1))
yfix = n("Where", [bad, negone, yexp], (1, 10, 10, 1))
grid = n("Concat", [xfix, yfix], (1, 10, 10, 2), axis=3)
gs = n("GridSample", ["input", grid], (1, 10, 10, 10),
       mode="nearest", padding_mode="zeros", align_corners=1)
n("Pad", [gs, padsP], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task124",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 16)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task124_cont.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task124_cont.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task124.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task124_cont.onnx"), t, run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

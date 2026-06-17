"""task231: rows continue their horizontal period, width doubles.
Global column period p: in[:,c]==in[:,c-p]. Detect via Conv(input,input)
horizontal-lag autocorrelation == H*(W-p); apply with ONE computed column-index
Gather on the free input -> free output. Cells past 2W gather all-zero col 29.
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


ax12 = ini([1, 2], np.int64)
ax13 = ini([1, 3], np.int64)
ax3 = ini([3], np.int64)
ax2 = ini([2], np.int64)
half = ini([0.5])
dxi = ini(np.arange(9, dtype=np.float32).reshape(1, 1, 1, 9))
prio = ini(np.array([0] + [100 - i for i in range(8)], np.float32))
sh9 = ini([9], np.int64)
sh1 = ini([1], np.int64)
ptab = ini(np.arange(9, dtype=np.float32))
ciota = ini(np.arange(30, dtype=np.float32))
ciota1 = ini(np.arange(1, 31, dtype=np.float32))
zerof = ini([0.0])
twof = ini([2.0])
c29 = ini([29.0])

corr = n("Conv", ["input", "input"], (1, 1, 1, 9), pads=[0, 0, 0, 8])
colsum = n("ReduceSum", ["input", ax12], (1, 1, 1, 30))
colp = n("Greater", [colsum, half], (1, 1, 1, 30), TP.BOOL)
colpf = n("Cast", [colp], (1, 1, 1, 30), to=TP.FLOAT)
W4 = n("ReduceSum", [colpf, ax3], (1, 1, 1, 1))
rowsum = n("ReduceSum", ["input", ax13], (1, 1, 30, 1))
rowp = n("Greater", [rowsum, half], (1, 1, 30, 1), TP.BOOL)
rowpf = n("Cast", [rowp], (1, 1, 30, 1), to=TP.FLOAT)
H4 = n("ReduceSum", [rowpf, ax2], (1, 1, 1, 1))
wmd = n("Sub", [W4, dxi], (1, 1, 1, 9))
ov = n("Mul", [H4, wmd], (1, 1, 1, 9))
valid = n("Equal", [corr, ov], (1, 1, 1, 9), TP.BOOL)
validf = n("Cast", [valid], (1, 1, 1, 9), to=TP.FLOAT)
score = n("Mul", [validf, prio], (1, 1, 1, 9))
flat = n("Reshape", [score, sh9], (9,))
sel = n("ArgMax", [flat], (1,), TP.INT64, axis=0, keepdims=1)
p1 = n("Gather", [ptab, sel], (1,), axis=0)
W1 = n("Reshape", [W4, sh1], (1,))
H1 = n("Reshape", [H4, sh1], (1,))

a = n("Sub", [ciota1, W1], (30,))
b = n("Div", [a, p1], (30,))
d = n("Ceil", [b], (30,))
k = n("Max", [d, zerof], (30,))
kp = n("Mul", [k, p1], (30,))
xsrc = n("Sub", [ciota, kp], (30,))
w2 = n("Mul", [W1, twof], (1,))
over = n("GreaterOrEqual", [ciota, w2], (30,), TP.BOOL)
xfix = n("Where", [over, c29, xsrc], (30,))
idx = n("Cast", [xfix], (30,), TP.INT64, to=TP.INT64)
n("Gather", ["input", idx], (1, 10, 30, 30), out="output", axis=3)

graph = H.make_graph(
    nodes, "task231",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task231_period.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task231_period.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task231.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task231_period.onnx"), t, run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

"""task048: two 2x2 blocks of 2s + scattered 8s; output 1x1 = 8 iff the
blocks are connected by a 4-conn path of 8s, else 0. Verified 270/270 numpy
(4-conn, max BFS depth 8; grids <= 8x8).

Crop to 8x8. Block A = 2x2 at the first 2-cell (ArgMax row/col). Flood:
s' = Min(Conv(s, cross3x3), mask8) — gate folded into Min, 2 ops/step,
11 steps (depth 12 margin). Hit = ReduceMax(dilate(s) * blockB) > 0.
Answer one-hot = e0 + (e8-e0)*hit at (0,0); free Pad finish.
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


s2s = ini([2, 0, 0], np.int64); s2e = ini([3, 8, 8], np.int64)
s8s = ini([8, 0, 0], np.int64); s8e = ini([9, 8, 8], np.int64)
ax123 = ini([1, 2, 3], np.int64)
cross = ini(np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                     np.float16).reshape(1, 1, 3, 3), np.float16)
c1h = ini([1.0], np.float16)
chalf = ini([0.5], np.float16)
riota8 = ini(np.arange(8, dtype=np.float16).reshape(1, 1, 8, 1), np.float16)
ciota8 = ini(np.arange(8, dtype=np.float16).reshape(1, 1, 1, 8), np.float16)
e0 = ini(np.eye(10, dtype=np.float32)[0].reshape(1, 10, 1, 1))
e8me0 = ini((np.eye(10)[8] - np.eye(10)[0]).reshape(1, 10, 1, 1).astype(np.float32))
pads = ini([0, 0, 0, 0, 0, 0, 29, 29], np.int64)

ch2 = n("Slice", ["input", s2s, s2e, ax123], (1, 1, 8, 8))
ch8 = n("Slice", ["input", s8s, s8e, ax123], (1, 1, 8, 8))
ch2h = n("Cast", [ch2], (1, 1, 8, 8), F16, to=F16)
ch8h = n("Cast", [ch8], (1, 1, 8, 8), F16, to=F16)

# first 2-cell (top-left of block A)
rp = n("ReduceMax", [ch2h], (1, 1, 8, 1), F16, axes=[3], keepdims=1)
r2 = n("ArgMax", [rp], (1, 1, 1, 1), I64, axis=2, keepdims=1)
r2f = n("Cast", [r2], (1, 1, 1, 1), F16, to=F16)
rdiff = n("Sub", [riota8, r2f], (1, 1, 8, 1), F16)
rge = n("GreaterOrEqual", [rdiff, ini([0.0], np.float16)], (1, 1, 8, 1), BOOL)
rle = n("LessOrEqual", [rdiff, c1h], (1, 1, 8, 1), BOOL)
rband = n("And", [rge, rle], (1, 1, 8, 1), BOOL)
rsel0 = n("Equal", [riota8, r2f], (1, 1, 8, 1), BOOL)
rs0f = n("Cast", [rsel0], (1, 1, 8, 1), F16, to=F16)
rowsel = n("Mul", [ch2h, rs0f], (1, 1, 8, 8), F16)
cp = n("ReduceMax", [rowsel], (1, 1, 1, 8), F16, axes=[2], keepdims=1)
c2 = n("ArgMax", [cp], (1, 1, 1, 1), I64, axis=3, keepdims=1)
c2f = n("Cast", [c2], (1, 1, 1, 1), F16, to=F16)
cdiff = n("Sub", [ciota8, c2f], (1, 1, 1, 8), F16)
cge = n("GreaterOrEqual", [cdiff, ini([0.0], np.float16)], (1, 1, 1, 8), BOOL)
cle = n("LessOrEqual", [cdiff, c1h], (1, 1, 1, 8), BOOL)
cband = n("And", [cge, cle], (1, 1, 1, 8), BOOL)
bandb = n("And", [rband, cband], (1, 1, 8, 8), BOOL)
Af = n("Cast", [bandb], (1, 1, 8, 8), F16, to=F16)
Bf = n("Sub", [ch2h, Af], (1, 1, 8, 8), F16)

# flood: s = Min(Conv(s, cross), mask8), 11 steps
s = Af
for _ in range(11):
    d = n("Conv", [s, cross], (1, 1, 8, 8), F16, pads=[1, 1, 1, 1])
    s = n("Min", [d, ch8h], (1, 1, 8, 8), F16)

dil = n("Conv", [s, cross], (1, 1, 8, 8), F16, pads=[1, 1, 1, 1])
hitp = n("Mul", [dil, Bf], (1, 1, 8, 8), F16)
hm = n("ReduceMax", [hitp], (1, 1, 1, 1), F16, axes=[2, 3], keepdims=1)
hb = n("Greater", [hm, chalf], (1, 1, 1, 1), BOOL)
hf = n("Cast", [hb], (1, 1, 1, 1), to=TP.FLOAT)
dv = n("Mul", [e8me0, hf], (1, 10, 1, 1))
ans = n("Add", [dv, e0], (1, 10, 1, 1))
n("Pad", [ans, pads], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task048",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task048_bridge.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task048_bridge.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task048.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task048_bridge.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

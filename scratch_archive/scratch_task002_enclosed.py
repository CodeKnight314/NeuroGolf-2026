"""task002: fill 4-conn enclosed zeros with color 4 (walls always color 3,
grids <= 20x20). Verified 268/268 numpy.

Flood fill on a 20x20 f16 crop, but seeded with all zeros that have a
straight wall-free line to the boundary (4 directional running-max MaxPools,
kernel 20x1 with one-sided pads) — cuts required flood depth from 21 to 8
(data max; 14 steps = 1.75x margin). Flood step s' = Min(Conv(s, cross), pass)
per findings. Finish: V = 100 - 97w - z*(96+4s), Pad(value=100) to 30x30,
Equal palette bool output free.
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


ax123 = ini([1, 2, 3], np.int64)
s3 = ini([3, 0, 0], np.int64); e3 = ini([4, 20, 20], np.int64)
s0 = ini([0, 0, 0], np.int64); e0 = ini([1, 20, 20], np.int64)
cross = ini(np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                     np.float16).reshape(1, 1, 3, 3), np.float16)
c1h = ini([1.0], np.float16)
k4 = ini([4.0], np.float16); k96 = ini([96.0], np.float16)
k97 = ini([97.0], np.float16); c100h = ini([100.0], np.float16)
padv = ini(np.float16(100.0), np.float16)
pads = ini([0, 0, 0, 0, 0, 0, 10, 10], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

w = n("Slice", ["input", s3, e3, ax123], (1, 1, 20, 20))
wh = n("Cast", [w], (1, 1, 20, 20), F16, to=F16)
z = n("Slice", ["input", s0, e0, ax123], (1, 1, 20, 20))
zh = n("Cast", [z], (1, 1, 20, 20), F16, to=F16)
pas = n("Sub", [c1h, wh], (1, 1, 20, 20), F16)

# blocked-direction masks: running max of walls toward each edge
bu = n("MaxPool", [wh], (1, 1, 20, 20), F16, kernel_shape=[20, 1], pads=[19, 0, 0, 0])
bd = n("MaxPool", [wh], (1, 1, 20, 20), F16, kernel_shape=[20, 1], pads=[0, 0, 19, 0])
bl = n("MaxPool", [wh], (1, 1, 20, 20), F16, kernel_shape=[1, 20], pads=[0, 19, 0, 0])
br = n("MaxPool", [wh], (1, 1, 20, 20), F16, kernel_shape=[1, 20], pads=[0, 0, 0, 19])
m1 = n("Min", [bu, bd], (1, 1, 20, 20), F16)
m2 = n("Min", [bl, br], (1, 1, 20, 20), F16)
bm = n("Min", [m1, m2], (1, 1, 20, 20), F16)
vis = n("Sub", [c1h, bm], (1, 1, 20, 20), F16)
s = n("Min", [vis, pas], (1, 1, 20, 20), F16)

for _ in range(14):
    d = n("Conv", [s, cross], (1, 1, 20, 20), F16, pads=[1, 1, 1, 1])
    s = n("Min", [d, pas], (1, 1, 20, 20), F16)

# V = 100 - 97*w - z*(96 + 4*s): wall->3, reached 0->0, enclosed->4, off-grid->100
q = n("Mul", [s, k4], (1, 1, 20, 20), F16)
q2 = n("Add", [q, k96], (1, 1, 20, 20), F16)
zt = n("Mul", [zh, q2], (1, 1, 20, 20), F16)
wt = n("Mul", [wh, k97], (1, 1, 20, 20), F16)
a1 = n("Add", [wt, zt], (1, 1, 20, 20), F16)
V20 = n("Sub", [c100h, a1], (1, 1, 20, 20), F16)
Vf = n("Pad", [V20, pads, padv], (1, 1, 30, 30), F16)
n("Equal", [Vf, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task002",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task002_enclosed.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task002_enclosed.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task002.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task002_enclosed.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

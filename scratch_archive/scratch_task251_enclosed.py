"""task251: fill 4-conn enclosed zeros (rect-box interiors) with color 1;
walls color 2, grids 8x8..12x12. Verified 266/266 numpy.

Same construction as task002 (visibility-seeded flood) at 12x12: after
seeding zeros with a straight wall-free line to the boundary, residual depth
is 1 (data max) -> 4 steps = 4x margin. V = 100 - 98w - z*(99+s).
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
s3 = ini([2, 0, 0], np.int64); e3 = ini([3, 12, 12], np.int64)
s0 = ini([0, 0, 0], np.int64); e0 = ini([1, 12, 12], np.int64)
cross = ini(np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                     np.float16).reshape(1, 1, 3, 3), np.float16)
c1h = ini([1.0], np.float16)
k99 = ini([99.0], np.float16)
k98 = ini([98.0], np.float16); c100h = ini([100.0], np.float16)
padv = ini(np.float16(100.0), np.float16)
pads = ini([0, 0, 0, 0, 0, 0, 18, 18], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

w = n("Slice", ["input", s3, e3, ax123], (1, 1, 12, 12))
wh = n("Cast", [w], (1, 1, 12, 12), F16, to=F16)
z = n("Slice", ["input", s0, e0, ax123], (1, 1, 12, 12))
zh = n("Cast", [z], (1, 1, 12, 12), F16, to=F16)
pas = n("Sub", [c1h, wh], (1, 1, 12, 12), F16)

# blocked-direction masks: running max of walls toward each edge
bu = n("MaxPool", [wh], (1, 1, 12, 12), F16, kernel_shape=[12, 1], pads=[11, 0, 0, 0])
bd = n("MaxPool", [wh], (1, 1, 12, 12), F16, kernel_shape=[12, 1], pads=[0, 0, 11, 0])
bl = n("MaxPool", [wh], (1, 1, 12, 12), F16, kernel_shape=[1, 12], pads=[0, 11, 0, 0])
br = n("MaxPool", [wh], (1, 1, 12, 12), F16, kernel_shape=[1, 12], pads=[0, 0, 0, 11])
m1 = n("Min", [bu, bd], (1, 1, 12, 12), F16)
m2 = n("Min", [bl, br], (1, 1, 12, 12), F16)
bm = n("Min", [m1, m2], (1, 1, 12, 12), F16)
vis = n("Sub", [c1h, bm], (1, 1, 12, 12), F16)
s = n("Min", [vis, pas], (1, 1, 12, 12), F16)

for _ in range(4):
    d = n("Conv", [s, cross], (1, 1, 12, 12), F16, pads=[1, 1, 1, 1])
    s = n("Min", [d, pas], (1, 1, 12, 12), F16)

# V = 100 - 98*w - z*(99 + s): wall->2, reached 0->0, enclosed->1, off-grid->100
q2 = n("Add", [s, k99], (1, 1, 12, 12), F16)
zt = n("Mul", [zh, q2], (1, 1, 12, 12), F16)
wt = n("Mul", [wh, k98], (1, 1, 12, 12), F16)
a1 = n("Add", [wt, zt], (1, 1, 12, 12), F16)
V20 = n("Sub", [c100h, a1], (1, 1, 12, 12), F16)
Vf = n("Pad", [V20, pads, padv], (1, 1, 30, 30), F16)
n("Equal", [Vf, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task251",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task251_enclosed.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task251_enclosed.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task251.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task251_enclosed.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

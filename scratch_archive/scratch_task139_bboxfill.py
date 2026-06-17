"""task139: 9x9 grids (always), 2-8 small 4-shapes (bboxes <= 3x3); zeros
inside each shape's bounding box become 7. Verified 265/265.

Because bboxes are <= 3x3 and components span every row/col of their bbox,
bbox membership == "4 within +-2 in the row AND 4 within +-2 in the column"
(exact on all 265): two 1-D MaxPools on the ch4 plane. Fixed 9x9 grid means
no sentinels at all; Equal palette at 9x9 (810B beats the 1800B f16 Pad at
K<14) + free bool-Pad output.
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


K = 9
s4 = ini([4, 0, 0], np.int64); e4 = ini([5, K, K], np.int64)
ax123 = ini([1, 2, 3], np.int64)
chalf = ini([0.5], np.float16)
c4h = ini([4.0], np.float16)
c7h = ini([7.0], np.float16)
zeroh = ini([0.0], np.float16)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

m4 = n("Slice", ["input", s4, e4, ax123], (1, 1, K, K))
m4h = n("Cast", [m4], (1, 1, K, K), F16, to=F16)
rowok = n("MaxPool", [m4h], (1, 1, K, K), F16,
          kernel_shape=[1, 5], pads=[0, 2, 0, 2])
colok = n("MaxPool", [m4h], (1, 1, K, K), F16,
          kernel_shape=[5, 1], pads=[2, 0, 2, 0])
both = n("Mul", [rowok, colok], (1, 1, K, K), F16)
bothb = n("Greater", [both, chalf], (1, 1, K, K), BOOL)
m4b = n("Greater", [m4h, chalf], (1, 1, K, K), BOOL)
W7 = n("Where", [bothb, c7h, zeroh], (1, 1, K, K), F16)
V = n("Where", [m4b, c4h, W7], (1, 1, K, K), F16)
eq = n("Equal", [V, pal], (1, 10, K, K), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task139",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task139_bboxfill.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task139_bboxfill.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task139.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task139_bboxfill.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

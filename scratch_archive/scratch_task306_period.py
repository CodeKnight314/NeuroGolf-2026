"""task306: period-10 periodic completion (rule = banked 10-node
model): every cell = union of its period-10 translates (both axes);
grids 19x{9,19,29}, no cross-tile color conflicts (mined) so the
union is a MAX over translates of the value plane.

Golf vs banked (64169): V-plane MaxPool(3x3, dilations 10) + Tile +
Occ-gated pal-Equal — replaces 10-channel grouped convs, (1,10,30,30)
f32 Tile (36000B) and gocc Mul.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
BOOL = TP.BOOL
nodes, inits, vinfo = [], [], []
cnt_ = 0
N = 30


def ini(arr, dtype=np.float32, name=None):
    global cnt_
    nm = name or f"i{cnt_}"
    cnt_ += 1
    inits.append(onnx.numpy_helper.from_array(np.asarray(arr, dtype), nm))
    return nm


def n(op, ins, shape, tp=TP.FLOAT, out=None, **attrs):
    global cnt_
    nm = out or f"t{cnt_}"
    cnt_ += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


arangeW = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
onesW = ini(np.ones((1, 10, 1, 1), np.float32))
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
reps = ini([1, 1, 3, 3], np.int64)

V = n("Conv", ["input", arangeW], (1, 1, N, N))
Vh = n("Cast", [V], (1, 1, N, N), F16, to=F16)
Occ = n("Conv", ["input", onesW], (1, 1, N, N))
Occh = n("Cast", [Occ], (1, 1, N, N), F16, to=F16)
Vu = n("MaxPool", [Vh], (1, 1, 10, 10), F16, kernel_shape=[3, 3],
       dilations=[10, 10], pads=[0, 0, 0, 0], strides=[1, 1])
Vt = n("Tile", [Vu, reps], (1, 1, N, N), F16)
Vg = n("Mul", [Vt, Occh], (1, 1, N, N), F16)
V3 = n("Add", [Vg, Occh], (1, 1, N, N), F16)
n("Equal", [V3, pal1], (1, 10, N, N), BOOL, out="output")

graph = H.make_graph(
    nodes, "task306",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task306_period.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task306_period.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task306.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task306_period.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()

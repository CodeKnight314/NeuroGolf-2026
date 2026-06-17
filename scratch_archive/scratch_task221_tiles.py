"""task221: 3x3 input; B = #zero cells; output (3B)x(3B) with the input tiled
into the first 9-B block positions in raster order. Verified 267/267.

Two-driver ConvTranspose (task315 pattern): X = [stamp-driver, ch0-driver]
(1,2,10,10) f16, W = [patch, ch0-ones] (2,10,3,3) f16, strides 3 -> free
(1,10,30,30) f16 output. Drivers from Less/And on (1,1,10,10) block-index
arithmetic; B from the free ch0 count.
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
s0 = ini([0], np.int64); e1 = ini([1], np.int64); ax1i = ini([1], np.int64)
ninef = ini([9.0])
biota = ini(np.arange(10, dtype=np.float32).reshape(1, 1, 10, 1))
bjota = ini(np.arange(10, dtype=np.float32).reshape(1, 1, 1, 10))
s3 = ini([0, 0], np.int64); e3 = ini([3, 3], np.int64); ax23s = ini([2, 3], np.int64)
w1 = np.zeros((1, 10, 3, 3), np.float16); w1[0, 0] = 1
W1 = ini(w1, np.float16)

counts = n("ReduceSum", ["input", ax23], (1, 10, 1, 1))
B = n("Slice", [counts, s0, e1, ax1i], (1, 1, 1, 1))
cntn = n("Sub", [ninef, B], (1, 1, 1, 1))

lin0 = n("Mul", [biota, B], (1, 1, 10, 1))
lin = n("Add", [lin0, bjota], (1, 1, 10, 10))
c1 = n("Less", [lin, cntn], (1, 1, 10, 10), TP.BOOL)
ri = n("Less", [biota, B], (1, 1, 10, 1), TP.BOOL)
rj = n("Less", [bjota, B], (1, 1, 1, 10), TP.BOOL)
reg = n("And", [ri, rj], (1, 1, 10, 10), TP.BOOL)
d1 = n("And", [c1, reg], (1, 1, 10, 10), TP.BOOL)
nc1 = n("Not", [c1], (1, 1, 10, 10), TP.BOOL)
d2 = n("And", [nc1, reg], (1, 1, 10, 10), TP.BOOL)
d1f = n("Cast", [d1], (1, 1, 10, 10), F16, to=F16)
d2f = n("Cast", [d2], (1, 1, 10, 10), F16, to=F16)
X = n("Concat", [d1f, d2f], (1, 2, 10, 10), F16, axis=1)

x3 = n("Slice", ["input", s3, e3, ax23s], (1, 10, 3, 3))
x3h = n("Cast", [x3], (1, 10, 3, 3), F16, to=F16)
W = n("Concat", [x3h, W1], (2, 10, 3, 3), F16, axis=0)
n("ConvTranspose", [X, W], (1, 10, 30, 30), F16, out="output", strides=[3, 3])

graph = H.make_graph(
    nodes, "task221",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", F16, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task221_tiles.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task221_tiles.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task221.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task221_tiles.onnx"), t, run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

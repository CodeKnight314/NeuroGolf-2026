"""task121: crop the 3x3 centered on the unique 8; replace the center 8 with
the blob color (unique non-8 nonzero in the crop). Verified 266/266.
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


ax23 = ini([2, 3], np.int64)
half = ini([0.5]); onef = ini([1.0])
w8r = np.zeros((1, 10, 1, 30), np.float32); w8r[0, 8] = 1
W8r = ini(w8r)
w8c = np.zeros((1, 10, 30, 1), np.float32); w8c[0, 8] = 1
W8c = ini(w8c)
iota3c = ini(((np.arange(3) - 1 - 14.5) / 14.5).astype(np.float32).reshape(1, 1, 3, 1))
iota3r = ini(((np.arange(3) - 1 - 14.5) / 14.5).astype(np.float32).reshape(1, 3, 1, 1))
zc = ini(np.zeros((1, 1, 3, 1), np.float32))
zr = ini(np.zeros((1, 3, 1, 1), np.float32))
inv145 = ini([1.0 / 14.5])
blobm = np.ones((1, 10, 1, 1), np.float32); blobm[0, 0] = 0; blobm[0, 8] = 0
blobmi = ini(blobm)
cmask = np.zeros((1, 1, 3, 3), bool); cmask[0, 0, 1, 1] = True
cmaski = ini(cmask, bool)
padsP = ini([0, 0, 0, 0, 0, 0, 27, 27], np.int64)

r8 = n("Conv", ["input", W8r], (1, 1, 30, 1))
c8 = n("Conv", ["input", W8c], (1, 1, 1, 30))
hr = n("ArgMax", [r8], (1, 1, 1, 1), TP.INT64, axis=2, keepdims=1)
hc = n("ArgMax", [c8], (1, 1, 1, 1), TP.INT64, axis=3, keepdims=1)
hrf = n("Cast", [hr], (1, 1, 1, 1), to=TP.FLOAT)
hcf = n("Cast", [hc], (1, 1, 1, 1), to=TP.FLOAT)
hrn = n("Mul", [hrf, inv145], (1, 1, 1, 1))
hcn = n("Mul", [hcf, inv145], (1, 1, 1, 1))
xn = n("Add", [iota3c, hcn], (1, 1, 3, 1))
yn = n("Add", [iota3r, hrn], (1, 3, 1, 1))
xp = n("Concat", [xn, zc], (1, 1, 3, 2), axis=3)
yp = n("Concat", [zr, yn], (1, 3, 1, 2), axis=3)
grid = n("Add", [xp, yp], (1, 3, 3, 2))
crop = n("GridSample", ["input", grid], (1, 10, 3, 3),
         mode="nearest", padding_mode="zeros", align_corners=1)
cc = n("ReduceSum", [crop, ax23], (1, 10, 1, 1))
m = n("Mul", [cc, blobmi], (1, 10, 1, 1))
blob = n("Greater", [m, half], (1, 10, 1, 1), TP.BOOL)
blobf = n("Cast", [blob], (1, 10, 1, 1), to=TP.FLOAT)
out3 = n("Where", [cmaski, blobf, crop], (1, 10, 3, 3))
n("Pad", [out3, padsP], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task121",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 16)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task121_marked.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task121_marked.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task121.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task121_marked.onnx"), t, run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

"""task166: 0-cells inside the 8s' bounding box become 2. 266/266.

m2 = Greater(Einsum("bchw,c,efhg,ijkw->bhw", input, e0, rin4, cin4), 0.5)
 — ONE einsum folds [cell==0] * [row in bbox] * [col in bbox]; the f32
plane is the only 2-D tensor. rin/cin = product of two directional
MaxPool running-maxes of the occupied-row indicator (interval mask).
output = Where(m2, onehot2, input) — free.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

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


e0 = ini([1.0] + [0.0] * 9)
nz10 = ini([0.0] + [1.0] * 9)
chalf = ini([0.5])
sh4r = ini([1, 1, 30, 1], np.int64)
sh4c = ini([1, 1, 1, 30], np.int64)
oh2 = ini(np.array([0, 0, 1] + [0] * 7, np.float32).reshape(1, 10, 1, 1))


def interval(eq, shp4, kern, padA, padB):
    occ = n("Einsum", ["input", nz10], (30,), equation=eq)
    occ4 = n("Reshape", [occ, shp4[0]], shp4[1])
    dn = n("MaxPool", [occ4], shp4[1], kernel_shape=kern, pads=padA)
    up = n("MaxPool", [occ4], shp4[1], kernel_shape=kern, pads=padB)
    return n("Mul", [dn, up], shp4[1])


rin = interval("bchw,c->h", (sh4r, (1, 1, 30, 1)), [30, 1],
               [29, 0, 0, 0], [0, 0, 29, 0])
cin = interval("bchw,c->w", (sh4c, (1, 1, 1, 30)), [1, 30],
               [0, 29, 0, 0], [0, 0, 0, 29])

m2f = n("Einsum", ["input", e0, rin, cin], (1, 30, 30),
        equation="bchw,c,efhg,ijkw->bhw")
m2 = n("Greater", [m2f, chalf], (1, 30, 30), BOOL)
n("Where", [m2, oh2, "input"], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task166",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task166_bboxfill2.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task166_bboxfill2.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task166.json"))
    bad = tot_ = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            gg = np.array(ex["input"])
            if max(gg.shape) > 30:
                continue
            tot_ += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot_-bad}/{tot_}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task166_bboxfill2.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

"""task291: several solid rectangles, one has a hole; output 1x1 = holed
rectangle's color. Holed <=> not all occupied rows have equal width:
sum(rowcnt^2) < max(rowcnt)*count (strict, per channel). 265/265 numpy.

rowcnt (1,10,30,1) is the only big tensor; per-channel scalars from there;
answer one-hot (1,10,1,1) placed at (0,0) by a FREE final Pad.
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


ax3 = ini([3], np.int64); ax2 = ini([2], np.int64)
chalf = ini([0.5])
nzmask = ini(np.array([0] + [1] * 9, np.float32).reshape(1, 10, 1, 1))
pads = ini([0, 0, 0, 0, 0, 0, 29, 29], np.int64)

rowcnt = n("ReduceSum", ["input", ax3], (1, 10, 30, 1), keepdims=1)
w = n("ReduceMax", [rowcnt], (1, 10, 1, 1), axes=[2], keepdims=1)
cn = n("ReduceSum", [rowcnt, ax2], (1, 10, 1, 1), keepdims=1)
sq = n("Mul", [rowcnt, rowcnt], (1, 10, 30, 1))
s2 = n("ReduceSum", [sq, ax2], (1, 10, 1, 1), keepdims=1)
wc = n("Mul", [w, cn], (1, 10, 1, 1))
holed = n("Less", [s2, wc], (1, 10, 1, 1), BOOL)
pres = n("Greater", [cn, chalf], (1, 10, 1, 1), BOOL)
hp = n("And", [holed, pres], (1, 10, 1, 1), BOOL)
hf = n("Cast", [hp], (1, 10, 1, 1), to=TP.FLOAT)
clean = n("Mul", [hf, nzmask], (1, 10, 1, 1))
n("Pad", [clean, pads], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task291",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task291_hole.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task291_hole.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task291.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task291_hole.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

"""task022: small pieces each carrying a 5-marker; output 3x3 = all pieces
overlaid aligned on their 5s (center = 5). Verified 266/266 numpy, zero
off-center conflicts (sum == overlay). 11x11 grids.

ONE dynamic-weight Conv does the whole overlay: out3 = Conv(IV-plane
(1,1,11,11), W = ch5-mask (1,1,11,11) sliced straight off input, pads 1)
-> (1,1,3,3): out[i,j] = sum over 5s of IV[5pos + (i-1, j-1)]. Center
(5 * n5) overwritten by a const-mask Where. Equal palette at 3x3 + bool Pad
free output.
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


ax23 = ini([2, 3], np.int64)
ax123 = ini([1, 2, 3], np.int64)
vals10 = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
s11 = ini([0, 0], np.int64); e11 = ini([11, 11], np.int64)
s5 = ini([5, 0, 0], np.int64); e5 = ini([6, 11, 11], np.int64)
cmask = ini(np.eye(3, dtype=bool)[1].reshape(1, 1, 1, 3) *
            np.eye(3, dtype=bool)[1].reshape(1, 1, 3, 1), bool)
c5f = ini([5.0])
padsb = ini([0, 0, 0, 0, 0, 0, 27, 27], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

IVf = n("Conv", ["input", vals10], (1, 1, 30, 30))
IVc = n("Slice", [IVf, s11, e11, ax23], (1, 1, 11, 11))
M5 = n("Slice", ["input", s5, e5, ax123], (1, 1, 11, 11))
O3 = n("Conv", [IVc, M5], (1, 1, 3, 3), pads=[1, 1, 1, 1])
V3 = n("Where", [cmask, c5f, O3], (1, 1, 3, 3))
V3h = n("Cast", [V3], (1, 1, 3, 3), F16, to=F16)
eq = n("Equal", [V3h, pal], (1, 10, 3, 3), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task022",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task022_overlay.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task022_overlay.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task022.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task022_overlay.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

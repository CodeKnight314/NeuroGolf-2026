"""task315: 3x3 -> 9x9; the pattern is stamped at each tile whose input cell
is 2. Verified 266/266. ONE strided ConvTranspose: out =
ConvT(ch2-mask (1,1,3,3), value-kernel (1,1,3,3), strides 3) -> (1,1,9,9).
Equal at 9x9 + free bool-Pad; fixed sizes, no sentinels.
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


s2c = ini([2, 0, 0], np.int64); e2c = ini([3, 3, 3], np.int64)
s0c = ini([0, 0, 0], np.int64); e0c = ini([10, 3, 3], np.int64)
ax123 = ini([1, 2, 3], np.int64)
chiW = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
padsb = ini([0, 0, 0, 0, 0, 0, 21, 21], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

m2 = n("Slice", ["input", s2c, e2c, ax123], (1, 1, 3, 3))
m2h = n("Cast", [m2], (1, 1, 3, 3), F16, to=F16)
c9 = n("Slice", ["input", s0c, e0c, ax123], (1, 10, 3, 3))
Vk = n("Conv", [c9, chiW], (1, 1, 3, 3))
Vkh = n("Cast", [Vk], (1, 1, 3, 3), F16, to=F16)
V = n("ConvTranspose", [m2h, Vkh], (1, 1, 9, 9), F16, strides=[3, 3])
eq = n("Equal", [V, pal], (1, 10, 9, 9), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task315",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task315_fractal.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task315_fractal.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task315.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task315_fractal.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

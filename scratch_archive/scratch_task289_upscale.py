"""task289: 3x3 input upscaled kx nearest-neighbor, k = #distinct nonzero colors.

out = E @ x3 @ E^T per channel, with E (30,3) the computed block-expansion
matrix: E[r,j] = (r >= j*k) & (r < (j+1)*k). Final MatMul writes "output" free.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = "--f16" in sys.argv
DT = TP.FLOAT16 if F16 else TP.FLOAT
NPDT = np.float16 if F16 else np.float32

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
ax1 = ini([1], np.int64)
half = ini([0.5])
nzmask = ini([[0] + [1] * 9], np.float32)  # (1,10) -> reshape later? keep (1,10,1,1)
inits.pop()
cnt -= 1
nzmask = ini(np.array([0] + [1] * 9, np.float32).reshape(1, 10, 1, 1))
c012 = ini([0.0, 1.0, 2.0])
c123 = ini([1.0, 2.0, 3.0])
sh1 = ini([1], np.int64)
sh31 = ini([3, 1], np.int64)
iota = ini(np.arange(30, dtype=np.float32).reshape(30, 1))
iotaT = ini(np.arange(30, dtype=np.float32).reshape(1, 30))
st = ini([0, 0], np.int64)
en = ini([3, 3], np.int64)
axs = ini([2, 3], np.int64)

counts = n("ReduceSum", ["input", ax23], (1, 10, 1, 1))
pres = n("Greater", [counts, half], (1, 10, 1, 1), TP.BOOL)
pf = n("Cast", [pres], (1, 10, 1, 1), to=TP.FLOAT)
pm = n("Mul", [pf, nzmask], (1, 10, 1, 1))
k4 = n("ReduceSum", [pm, ax1], (1, 1, 1, 1))
k1 = n("Reshape", [k4, sh1], (1,))
lo = n("Mul", [k1, c012], (3,))
hi = n("Mul", [k1, c123], (3,))
loc = n("Reshape", [lo, sh31], (3, 1))
hic = n("Reshape", [hi, sh31], (3, 1))

ge = n("GreaterOrEqual", [iota, lo], (30, 3), TP.BOOL)
lt = n("Less", [iota, hi], (30, 3), TP.BOOL)
Eb = n("And", [ge, lt], (30, 3), TP.BOOL)
E = n("Cast", [Eb], (30, 3), DT, to=DT)
geT = n("GreaterOrEqual", [iotaT, loc], (3, 30), TP.BOOL)
ltT = n("Less", [iotaT, hic], (3, 30), TP.BOOL)
EbT = n("And", [geT, ltT], (3, 30), TP.BOOL)
ET = n("Cast", [EbT], (3, 30), DT, to=DT)

x3 = n("Slice", ["input", st, en, axs], (1, 10, 3, 3))
if F16:
    x3 = n("Cast", [x3], (1, 10, 3, 3), TP.FLOAT16, to=TP.FLOAT16)
m1 = n("MatMul", [E, x3], (1, 10, 30, 3), DT)
n("MatMul", [m1, ET], (1, 10, 30, 30), DT, out="output")

graph = H.make_graph(
    nodes, "task289",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", DT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
path = f"/tmp/ng/task289_up{'16' if F16 else '32'}.onnx"
onnx.save(model, path)


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for c in range(10):
        x[0, c, :Hh, :Ww] = (gg == c)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task289.json"))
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
    r = scorer.evaluate(onnx.load(path), t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

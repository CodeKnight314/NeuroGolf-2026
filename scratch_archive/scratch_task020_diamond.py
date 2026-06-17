"""task020: complete the 4-fold-symmetric 13-cell diamond pattern (center,
diag ring, edge mids, corners — each class one color, >=1 cell present).
Verified 266/266 numpy; 10x10 grids; center fit always unique.

Center localization: fit = Conv(occ, 13-cell template, pads 2); center is
the unique cell with fit == total nonzero count (every input cell must lie
in the template). Class colors = Conv-sum / Conv-count at the center (f16
division exact for int results <= 9). Stamp = ConvTranspose of the 4-channel
color-weighted center mask with the same class kernels (Conv and ConvT
weights share one (4,1,5,5) initializer). Pad(value=100) + Equal palette.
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


OFF = [
    [(0, 0)],
    [(-1, -1), (-1, 1), (1, -1), (1, 1)],
    [(-2, 0), (2, 0), (0, -2), (0, 2)],
    [(-2, -2), (-2, 2), (2, -2), (2, 2)],
]
K4_np = np.zeros((4, 1, 5, 5), np.float16)
for ci, offs in enumerate(OFF):
    for dr, dc in offs:
        K4_np[ci, 0, dr + 2, dc + 2] = 1
T13_np = K4_np.sum(axis=0, keepdims=True)

ax123 = ini([1, 2, 3], np.int64)
ax23 = ini([2, 3], np.int64)
st9 = ini([1, 0, 0], np.int64); en9 = ini([10, 10, 10], np.int64)
vals9 = ini(np.arange(1, 10, dtype=np.float16).reshape(1, 9, 1, 1), np.float16)
ones9 = ini(np.ones((1, 9, 1, 1), np.float16), np.float16)
K4 = ini(K4_np, np.float16)
T13 = ini(T13_np, np.float16)
oneh = ini([1.0], np.float16)
padv = ini(np.float16(100.0), np.float16)
pads = ini([0, 0, 0, 0, 0, 0, 20, 20], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

E10 = ini(np.eye(10, 30, dtype=np.float32))
chio32 = ini(np.arange(10, dtype=np.float32))
nzv = ini([0.0] + [1.0] * 9)
onef32 = ini([1.0])
IVf = n("Einsum", [E10, "input", E10, chio32, onef32], (1, 1, 10, 10),
        equation="ih,bchw,jw,c,x->bxij")
IV = n("Cast", [IVf], (1, 1, 10, 10), F16, to=F16)
occf = n("Einsum", [E10, "input", E10, nzv, onef32], (1, 1, 10, 10),
         equation="ih,bchw,jw,c,x->bxij")
occ = n("Cast", [occf], (1, 1, 10, 10), F16, to=F16)
N = n("ReduceSum", [occ, ax23], (1, 1, 1, 1), F16, keepdims=1)
fit = n("Conv", [occ, T13], (1, 1, 10, 10), F16, pads=[2, 2, 2, 2])
cb = n("Equal", [fit, N], (1, 1, 10, 10), BOOL)
cf = n("Cast", [cb], (1, 1, 10, 10), F16, to=F16)
S4 = n("Conv", [IV, K4], (1, 4, 10, 10), F16, pads=[2, 2, 2, 2])
C4 = n("Conv", [occ, K4], (1, 4, 10, 10), F16, pads=[2, 2, 2, 2])
mS = n("Mul", [S4, cf], (1, 4, 10, 10), F16)
mC = n("Mul", [C4, cf], (1, 4, 10, 10), F16)
sS = n("ReduceSum", [mS, ax23], (1, 4, 1, 1), F16, keepdims=1)
sC = n("ReduceSum", [mC, ax23], (1, 4, 1, 1), F16, keepdims=1)
sCm = n("Max", [sC, oneh], (1, 4, 1, 1), F16)
cols = n("Div", [sS, sCm], (1, 4, 1, 1), F16)
cm4 = n("Mul", [cf, cols], (1, 4, 10, 10), F16)
V = n("ConvTranspose", [cm4, K4], (1, 1, 10, 10), F16, pads=[2, 2, 2, 2])
Vp = n("Pad", [V, pads, padv], (1, 1, 30, 30), F16)
n("Equal", [Vp, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task020",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task020_diamond.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task020_diamond.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task020.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task020_diamond.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

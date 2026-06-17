"""task298: concentric 1-px rings; colors shift outward one ring (periodic
sequence). Per-cell it's the color permutation v_k -> v_{k-1} (+ wrap for v_0
if unmapped). Whole transform = Conv(input, P (10,10,1,1)) with P computed
from the diagonal color sequence. Verified 267/267.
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


ax13 = ini([1, 3], np.int64); ax2 = ini([2], np.int64); ax1 = ini([1], np.int64)
half = ini([0.5]); halff = ini([0.5]); onef = ini([1.0])
g = ((np.arange(15) - 14.5) / 14.5).astype(np.float32)
gridI = ini(np.stack([g, g], -1).reshape(1, 15, 1, 2))
sh1015 = ini([1, 10, 15], np.int64)
kiota = ini(np.arange(15, dtype=np.float32).reshape(1, 1, 15))
pads01 = ini([0, 0, 1, 0, 0, 0, 0, 0], np.int64)
s0 = ini([0], np.int64); e15 = ini([15], np.int64); ax2i = ini([2], np.int64)
sv0 = ini([0], np.int64); ev1 = ini([1], np.int64)
sh10101 = ini([10, 10, 1, 1], np.int64)

D4 = n("GridSample", ["input", gridI], (1, 10, 15, 1),
       mode="nearest", padding_mode="zeros", align_corners=1)
Dm = n("Reshape", [D4, sh1015], (1, 10, 15))

rsum = n("ReduceSum", ["input", ax13], (1, 1, 30, 1))
rp = n("Greater", [rsum, half], (1, 1, 30, 1), TP.BOOL)
rpf = n("Cast", [rp], (1, 1, 30, 1), to=TP.FLOAT)
Nn = n("ReduceSum", [rpf, ax2], (1, 1, 1, 1))
Rn = n("Mul", [Nn, halff], (1, 1, 1, 1))
R3 = n("Reshape", [Rn, ini([1, 1, 1], np.int64)], (1, 1, 1))
km = n("Less", [kiota, R3], (1, 1, 15), TP.BOOL)
kmf = n("Cast", [km], (1, 1, 15), to=TP.FLOAT)
Dmask = n("Mul", [Dm, kmf], (1, 10, 15))
DmaskT = n("Transpose", [Dmask], (1, 15, 10), perm=[0, 2, 1])

Dpad = n("Pad", [D4, pads01], (1, 10, 16, 1))
Dprev4 = n("Slice", [Dpad, s0, e15, ax2i], (1, 10, 15, 1))
Dprev = n("Reshape", [Dprev4, sh1015], (1, 10, 15))
P1 = n("MatMul", [Dprev, DmaskT], (1, 10, 10))
Pc = n("Min", [P1, onef], (1, 10, 10))

v0 = n("Slice", [Dm, sv0, ev1, ax2i], (1, 10, 1))
colv0 = n("MatMul", [Pc, v0], (1, 10, 1))
tot = n("ReduceSum", [colv0, ax1], (1, 1, 1))
need = n("Less", [tot, half], (1, 1, 1), TP.BOOL)
needf = n("Cast", [need], (1, 1, 1), to=TP.FLOAT)
Rm1 = n("Sub", [R3, onef], (1, 1, 1))
R1h = n("Equal", [kiota, Rm1], (1, 1, 15), TP.BOOL)
R1f = n("Cast", [R1h], (1, 1, 15), to=TP.FLOAT)
R1T = n("Transpose", [R1f], (1, 15, 1), perm=[0, 2, 1])
vlast = n("MatMul", [Dm, R1T], (1, 10, 1))
v0T = n("Transpose", [v0], (1, 1, 10), perm=[0, 2, 1])
outerw = n("MatMul", [vlast, v0T], (1, 10, 10))
gated = n("Mul", [outerw, needf], (1, 10, 10))
P = n("Add", [Pc, gated], (1, 10, 10))
P4 = n("Reshape", [P, sh10101], (10, 10, 1, 1))
n("Conv", ["input", P4], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task298",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 16)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task298_rings.onnx")


def onehot(gg):
    x = np.zeros((1, 10, 30, 30), np.float32)
    a = np.array(gg)
    Hh, Ww = a.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (a == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task298_rings.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task298.json"))
    bad = tot_ = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            tot_ += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot_-bad}/{tot_}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task298_rings.onnx"), t, run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

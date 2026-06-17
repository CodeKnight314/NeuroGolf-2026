"""task341: two solid rectangles on a 10x10 grid (always 10x10); output adds
an 8-rectangle bridging the gap: full gap extent x (intersection of their
perpendicular spans, eroded by 1 each side). Verified 266/266.

Decomposition (orientation-agnostic, no bbox math):
- between-ness: mv = U & D & empty with U/D inclusive directional running
  maxes of occ (asymmetric-pad MaxPools); mh = L & R & empty. The span
  intersection is automatic: a column (row) has cells with occ both above
  and below iff both rects cover it.
- erosion by 1: Conv(m, ones(1x3)) > 2.5 (and 3x1 for mh).
- bridge = bv | bh; bool-Pad to 30x30; free Where(bridge, 8-onehot, input).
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


K = 10
s0 = ini([0, 0, 0], np.int64); e0 = ini([1, K, K], np.int64)
ax123 = ini([1, 2, 3], np.int64)
oneh = ini([1.0], np.float16)
c25h = ini([2.5], np.float16)
ones13 = ini(np.ones((1, 1, 1, 3), np.float16), np.float16)
ones31 = ini(np.ones((1, 1, 3, 1), np.float16), np.float16)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
oh8 = ini(np.eye(10, dtype=np.float32)[8].reshape(1, 10, 1, 1))

ch0 = n("Slice", ["input", s0, e0, ax123], (1, 1, K, K))
ch0h = n("Cast", [ch0], (1, 1, K, K), F16, to=F16)
occ = n("Sub", [oneh, ch0h], (1, 1, K, K), F16)
U = n("MaxPool", [occ], (1, 1, K, K), F16,
      kernel_shape=[K, 1], pads=[K - 1, 0, 0, 0])
D = n("MaxPool", [occ], (1, 1, K, K), F16,
      kernel_shape=[K, 1], pads=[0, 0, K - 1, 0])
L = n("MaxPool", [occ], (1, 1, K, K), F16,
      kernel_shape=[1, K], pads=[0, K - 1, 0, 0])
R = n("MaxPool", [occ], (1, 1, K, K), F16,
      kernel_shape=[1, K], pads=[0, 0, 0, K - 1])
UD = n("Mul", [U, D], (1, 1, K, K), F16)
mv = n("Mul", [UD, ch0h], (1, 1, K, K), F16)
LR = n("Mul", [L, R], (1, 1, K, K), F16)
mh = n("Mul", [LR, ch0h], (1, 1, K, K), F16)
cv = n("Conv", [mv, ones13], (1, 1, K, K), F16, pads=[0, 1, 0, 1])
bv = n("Greater", [cv, c25h], (1, 1, K, K), BOOL)
ch_ = n("Conv", [mh, ones31], (1, 1, K, K), F16, pads=[1, 0, 1, 0])
bh = n("Greater", [ch_, c25h], (1, 1, K, K), BOOL)
br = n("Or", [bv, bh], (1, 1, K, K), BOOL)
br30 = n("Pad", [br, padsb], (1, 1, 30, 30), BOOL)
n("Where", [br30, oh8, "input"], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task341",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task341_bridge.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task341_bridge.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task341.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task341_bridge.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

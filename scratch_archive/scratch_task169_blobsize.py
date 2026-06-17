"""task169: 10x10; recolor each 4-connected 5-blob by 5 - cellcount
(4->1, 3->2, 2->3). Verified 266/266 (sizes 2-4, <=6 blobs).

Segmentation by flood-max ids + bincount:
- ids = (10r+c+1)*m5; three 4-conn max-flood steps, each =
  Mul(Max(MaxPool(3,1), MaxPool(1,3)), m5) — the two directional MaxPools
  compose the cross neighborhood without Pad/Slice shifts.
- per-blob counts = BINCOUNT via opset-16 ScatterND(reduction=add) into a
  (101,) vector indexed by the id; count plane = Gather back with the same
  flattened indices. (Opset 16 is grader-accepted: GridSample-16 verified.)
- V = (5 - count)*m5; Equal at 10x10 + free bool-Pad.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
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


G = 10
s5c = ini([5, 0, 0], np.int64); e5c = ini([6, G, G], np.int64)
ax123 = ini([1, 2, 3], np.int64)
ids0 = ini((np.arange(G)[:, None] * 10 + np.arange(G)[None, :] + 1)
           .reshape(1, 1, G, G).astype(np.float16), np.float16)
z101 = ini(np.zeros(101, np.float32))
sh1001 = ini([100, 1], np.int64)
sh100 = ini([100], np.int64)
shGG = ini([1, 1, G, G], np.int64)
c5h = ini([5.0], np.float16)
padsb = ini([0, 0, 0, 0, 0, 0, 30 - G, 30 - G], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

m5 = n("Slice", ["input", s5c, e5c, ax123], (1, 1, G, G))
m5h = n("Cast", [m5], (1, 1, G, G), F16, to=F16)
ids = n("Mul", [ids0, m5h], (1, 1, G, G), F16)
cur = ids
for _ in range(3):
    mv = n("MaxPool", [cur], (1, 1, G, G), F16, kernel_shape=[3, 1],
           pads=[1, 0, 1, 0])
    mh = n("MaxPool", [cur], (1, 1, G, G), F16, kernel_shape=[1, 3],
           pads=[0, 1, 0, 1])
    mx = n("Max", [mv, mh], (1, 1, G, G), F16)
    cur = n("Mul", [mx, m5h], (1, 1, G, G), F16)

idsf = n("Cast", [cur], (1, 1, G, G), to=F32)
idx2 = n("Reshape", [n("Cast", [idsf], (1, 1, G, G), I64, to=I64), sh1001],
         (100, 1), I64)
upd = n("Reshape", [n("Cast", [m5], (1, 1, G, G), to=F32), sh100], (100,))
bins = n("ScatterND", [z101, idx2, upd], (101,), reduction="add")
cntv = n("Gather", [bins, n("Reshape", [idx2, sh100], (100,), I64)],
         (100,), axis=0)
cnt2d = n("Reshape", [cntv, shGG], (1, 1, G, G))
cnth = n("Cast", [cnt2d], (1, 1, G, G), F16, to=F16)
val = n("Sub", [c5h, cnth], (1, 1, G, G), F16)
V = n("Mul", [val, m5h], (1, 1, G, G), F16)
eq = n("Equal", [V, pal], (1, 10, G, G), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task169",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 16)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task169_blobsize.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task169_blobsize.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task169.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task169_blobsize.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

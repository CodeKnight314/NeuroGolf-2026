"""task269: 3x3 input -> upscaled kx, k = number of DISTINCT nonzero colors
(2-8). Verified 266/266.

Tight encoding (~3.4K, was 5161):
- V4 = Pad(value-plane 3x3, 1 right/bottom, value=100) -> (1,1,4,4): the
  100-row/col doubles as the sentinel, so NO +100 adds anywhere.
- double Gather straight to 30x30 with idx = Min(Floor(iota30/k), 3) (i32);
  out-of-grid cells read the 100 pad row -> match nothing in the palette.
- Equal(G2, pal) at 30x30 = free output.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
I32 = TP.INT32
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


s0c = ini([0, 0, 0], np.int64); e0c = ini([10, 3, 3], np.int64)
ax123 = ini([1, 2, 3], np.int64)
ax23 = ini([2, 3], np.int64)
ax1i = ini([1], np.int64)
chiW = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
nzmask = ini(np.array([0] + [1]*9, np.float32).reshape(1, 10, 1, 1))
chalf = ini([0.5])
pads4 = ini([0, 0, 0, 0, 0, 0, 1, 1], np.int64)
c100s = ini(np.float16(100.0), np.float16)
i30r = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 30, 1), np.float16)
i30c = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30), np.float16)
c3h = ini([3.0], np.float16)
sh30 = ini([30], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

# k = distinct nonzero colors
counts = n("ReduceSum", ["input", ax23], (1, 10, 1, 1), keepdims=1)
presb = n("Greater", [counts, chalf], (1, 10, 1, 1), BOOL)
presf = n("Cast", [presb], (1, 10, 1, 1), to=F32)
pnz = n("Mul", [presf, nzmask], (1, 10, 1, 1))
kf = n("ReduceSum", [pnz, ax1i], (1, 1, 1, 1), keepdims=1)
kh = n("Cast", [kf], (1, 1, 1, 1), F16, to=F16)

# padded value plane
c9 = n("Slice", ["input", s0c, e0c, ax123], (1, 10, 3, 3))
V3 = n("Conv", [c9, chiW], (1, 1, 3, 3))
V3h = n("Cast", [V3], (1, 1, 3, 3), F16, to=F16)
V4 = n("Pad", [V3h, pads4, c100s], (1, 1, 4, 4), F16)


def upidx(iota, shape):
    d = n("Div", [iota, kh], shape, F16)
    f = n("Floor", [d], shape, F16)
    m = n("Min", [f, c3h], shape, F16)
    ii = n("Cast", [m], shape, I32, to=I32)
    return n("Reshape", [ii, sh30], (30,), I32)


idxR = upidx(i30r, (1, 1, 30, 1))
idxC = upidx(i30c, (1, 1, 1, 30))
G1 = n("Gather", [V4, idxR], (1, 1, 30, 4), F16, axis=2)
G2 = n("Gather", [G1, idxC], (1, 1, 30, 30), F16, axis=3)
n("Equal", [G2, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task269",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task269_distinctzoom.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task269_distinctzoom.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task269.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task269_distinctzoom.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

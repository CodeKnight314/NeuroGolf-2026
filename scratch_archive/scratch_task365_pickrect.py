"""task365: 10x10 with 2-3 solid pattern rectangles (8/1/2 mix, gap >= 2);
output = crop of the rectangle containing the MOST 2s (unique). 266/266.

Per-rect 2-count WITHOUT segmentation (solid rects):
- horizontal run-sum: per cell, lastzero-left = runningmax of
  Where(occ, -1, ciota) (one asymmetric MaxPool); nextzero-right =
  -runningmax of Where(occ, -100, -ciota), clipped to 10. Run 2-count =
  cumP[nextzero] - cumP[lastzero+1] with cumP = zero-padded row prefix sum
  (triangular MatMul) read by GatherElements.
- vertical run-sum of the horizontal sums (same machinery, axis 2) = the
  rect's total 2-count, constant on every cell of the rect.
- winner mask = Equal(total, ReduceMax) & occ; bbox via profile ArgMaxes;
  crop = 3-axis Slice of input (1,10,7,7) fixed over-read; 1x1 chiota Conv
  -> value plane; h/w sentinels kill over-read junk (neighbors are j>=w);
  Equal palette at 7x7 + free bool-Pad.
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


G = 10   # grid
K = 7    # crop canvas
s0c = ini([0, 0, 0], np.int64); e0c = ini([1, G, G], np.int64)
s2c = ini([2, 0, 0], np.int64); e2c = ini([3, G, G], np.int64)
ax123 = ini([1, 2, 3], np.int64)
ax23 = ini([2, 3], np.int64)
oneh = ini([1.0], np.float16)
chalf = ini([0.5], np.float16)
cm1h = ini([-1.0], np.float16)
cm100h = ini([-100.0], np.float16)
c10h = ini([10.0], np.float16)
c100h = ini([100.0], np.float16)
ciG = ini(np.arange(G, dtype=np.float16).reshape(1, 1, 1, G), np.float16)
nciG = ini(-np.arange(G, dtype=np.float16).reshape(1, 1, 1, G), np.float16)
riG = ini(np.arange(G, dtype=np.float16).reshape(1, 1, G, 1), np.float16)
nriG = ini(-np.arange(G, dtype=np.float16).reshape(1, 1, G, 1), np.float16)
U10 = ini(np.triu(np.ones((G, G), np.float16)), np.float16)
L10 = ini(np.tril(np.ones((G, G), np.float16)), np.float16)
padL = ini([0, 0, 0, 1, 0, 0, 0, 0], np.int64)
padT = ini([0, 0, 1, 0, 0, 0, 0, 0], np.int64)
sh1 = ini([1], np.int64)
z1i = ini([0], np.int64)
ext = ini([10, K, K], np.int64)
chiW = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
iK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
ciK = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
c1f = ini([1.0])
padsb = ini([0, 0, 0, 0, 0, 0, 30 - K, 30 - K], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

ch0 = n("Slice", ["input", s0c, e0c, ax123], (1, 1, G, G))
ch0h = n("Cast", [ch0], (1, 1, G, G), F16, to=F16)
occh = n("Sub", [oneh, ch0h], (1, 1, G, G), F16)
occb = n("Greater", [occh, chalf], (1, 1, G, G), BOOL)
m2 = n("Slice", ["input", s2c, e2c, ax123], (1, 1, G, G))
m2h = n("Cast", [m2], (1, 1, G, G), F16, to=F16)


def runsum(val, axis):
    """sum of val over the contiguous occ-run through each cell, along axis."""
    if axis == 3:
        iota, niota, kern, padl, padr = ciG, nciG, [1, G], [0, G-1, 0, 0], \
            [0, 0, 0, G-1]
        cum = n("MatMul", [val, U10], (1, 1, G, G), F16)
        cumP = n("Pad", [cum, padL], (1, 1, G, G+1), F16)
    else:
        iota, niota, kern, padl, padr = riG, nriG, [G, 1], [G-1, 0, 0, 0], \
            [0, 0, G-1, 0]
        cum = n("MatMul", [L10, val], (1, 1, G, G), F16)
        cumP = n("Pad", [cum, padT], (1, 1, G+1, G), F16)
    Zl = n("Where", [occb, cm1h, iota], (1, 1, G, G), F16)
    lastz = n("MaxPool", [Zl], (1, 1, G, G), F16, kernel_shape=kern,
              pads=padl)
    Zr = n("Where", [occb, cm100h, niota], (1, 1, G, G), F16)
    mpr = n("MaxPool", [Zr], (1, 1, G, G), F16, kernel_shape=kern, pads=padr)
    nz0 = n("Neg", [mpr], (1, 1, G, G), F16)
    nz = n("Min", [nz0, c10h], (1, 1, G, G), F16)
    iR = n("Cast", [nz], (1, 1, G, G), I32, to=I32)
    lz1 = n("Add", [lastz, oneh], (1, 1, G, G), F16)
    iL = n("Cast", [lz1], (1, 1, G, G), I32, to=I32)
    gR = n("GatherElements", [cumP, iR], (1, 1, G, G), F16, axis=axis)
    gL = n("GatherElements", [cumP, iL], (1, 1, G, G), F16, axis=axis)
    return n("Sub", [gR, gL], (1, 1, G, G), F16)


hs = runsum(m2h, 3)
vs = runsum(hs, 2)

gmax = n("ReduceMax", [vs], (1, 1, 1, 1), F16, axes=[2, 3], keepdims=1)
wb = n("Equal", [vs, gmax], (1, 1, G, G), BOOL)
wf = n("Cast", [wb], (1, 1, G, G), F16, to=F16)
wocc = n("Mul", [wf, occh], (1, 1, G, G), F16)
rprof = n("ReduceMax", [wocc], (1, 1, G, 1), F16, axes=[3], keepdims=1)
cprof = n("ReduceMax", [wocc], (1, 1, 1, G), F16, axes=[2], keepdims=1)
r0 = n("ArgMax", [rprof], (1, 1, 1, 1), I64, axis=2, keepdims=1)
r1 = n("ArgMax", [rprof], (1, 1, 1, 1), I64, axis=2, keepdims=1,
       select_last_index=1)
c0 = n("ArgMax", [cprof], (1, 1, 1, 1), I64, axis=3, keepdims=1)
c1 = n("ArgMax", [cprof], (1, 1, 1, 1), I64, axis=3, keepdims=1,
       select_last_index=1)
r0i = n("Reshape", [r0, sh1], (1,), I64)
c0i = n("Reshape", [c0, sh1], (1,), I64)
st = n("Concat", [z1i, r0i, c0i], (3,), I64, axis=0)
en = n("Add", [st, ext], (3,), I64)
crop = n("Slice", ["input", st, en, ax123], (1, 10, K, K))
Vf = n("Conv", [crop, chiW], (1, 1, K, K))
V = n("Cast", [Vf], (1, 1, K, K), F16, to=F16)

r0f = n("Cast", [r0], (1, 1, 1, 1), to=F32)
r1f = n("Cast", [r1], (1, 1, 1, 1), to=F32)
c0f = n("Cast", [c0], (1, 1, 1, 1), to=F32)
c1f_ = n("Cast", [c1], (1, 1, 1, 1), to=F32)
hf = n("Add", [n("Sub", [r1f, r0f], (1, 1, 1, 1)), c1f], (1, 1, 1, 1))
wfd = n("Add", [n("Sub", [c1f_, c0f], (1, 1, 1, 1)), c1f], (1, 1, 1, 1))
hh = n("Cast", [hf], (1, 1, 1, 1), F16, to=F16)
wh = n("Cast", [wfd], (1, 1, 1, 1), F16, to=F16)
rge = n("GreaterOrEqual", [iK, hh], (1, 1, K, 1), BOOL)
rgef = n("Cast", [rge], (1, 1, K, 1), F16, to=F16)
r100 = n("Mul", [rgef, c100h], (1, 1, K, 1), F16)
cge = n("GreaterOrEqual", [ciK, wh], (1, 1, 1, K), BOOL)
cgef = n("Cast", [cge], (1, 1, 1, K), F16, to=F16)
c100c = n("Mul", [cgef, c100h], (1, 1, 1, K), F16)
V1 = n("Add", [V, r100], (1, 1, K, K), F16)
V2 = n("Add", [V1, c100c], (1, 1, K, K), F16)
eq = n("Equal", [V2, pal], (1, 10, K, K), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task365",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task365_pickrect.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task365_pickrect.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task365.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task365_pickrect.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

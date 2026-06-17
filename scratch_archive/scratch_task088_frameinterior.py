"""task088: extract the marker-rectangle interior, recolored (numpy
267/267). Input has exactly two nonzero colors: a MARKER (always 4
cells at the corners of a rectangle) and a SHAPE (>=5 cells inside).
Output = the STRICT INTERIOR of the marker rectangle (rows r0+1..r1-1,
cols c0+1..c1-1), with shape cells painted in the MARKER colour and 0
elsewhere. Output is dynamic-size but always <= 10x10 locally.

Golf vs banked (63906): output region is tiny, so work on a KxK plane
(K=14 for margin) and Pad to 30, not full 30x30.
- marker channel = ArgMin of positive per-channel counts (marker=4 is
  the strict min: shape>=5, bg>=39). shape channel = ArgMax with bg
  (channel0) masked out.
- marker row/col OCCUPANCY via Einsum(chVm, input, "k,bkrc->br"/"bc")
  -> (1,30): the channel select is folded INTO the einsum so the two
  (1,10,30,1) ReduceMax planes never exist. bbox corners via iota.
  (einsums must run in f32 to match input, but these outputs are tiny.)
- the bool shape plane is gathered (channel-select f32 once) and
  double-Gather-shifted to the origin at KxK; bool gathers stay cheap.
- recolour with a color+1 value plane (bg->1, shape->F+1, outside->0),
  Pad to 30x30, Equal vs arange(1,11) re-one-hots for free.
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
cnt_ = 0
M = 30
K = 14


def ini(arr, dtype=np.float32, name=None):
    global cnt_
    nm = name or f"i{cnt_}"
    cnt_ += 1
    inits.append(onnx.numpy_helper.from_array(np.asarray(arr, dtype), nm))
    return nm


def n(op, ins, shape, tp=TP.FLOAT, out=None, **attrs):
    global cnt_
    nm = out or f"t{cnt_}"
    cnt_ += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


SCH = (1, 10, 1, 1)
SS = (1, 1, 1, 1)
SR = (1, 1, M, 1)
SC = (1, 1, 1, M)

pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)
chan0 = ini((np.arange(10) == 0).reshape(1, 10, 1, 1), np.bool_)
BIG = ini(np.float32(9e9).reshape(1, 1, 1, 1), np.float32)
zf32 = ini(np.float32(0.0).reshape(1, 1, 1, 1), np.float32)
half = ini(np.float32(0.5), np.float32)
oneh = ini(np.float16(1.0), np.float16)
zeroh = ini(np.float16(0.0), np.float16)
c29h = ini(np.float16(M - 1.0), np.float16)
arange10i = ini(np.arange(10, dtype=np.int64), np.int64)
iotaR = ini(np.arange(M, dtype=np.float16).reshape(1, 1, M, 1), np.float16)
iotaC = ini(np.arange(M, dtype=np.float16).reshape(1, 1, 1, M), np.float16)
arow = ini(np.arange(M, dtype=np.float16).reshape(1, M), np.float16)
iotaKk1 = ini(np.arange(K, dtype=np.float16).reshape(K, 1), np.float16)
iotaKi = ini(np.arange(K, dtype=np.int64), np.int64)
iotaKr = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
iotaKc = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
c29i = ini(np.int64(M - 1), np.int64)
ax23 = ini([2, 3], np.int64)
sh1 = ini([1], np.int64)
sh1111 = ini([1, 1, 1, 1], np.int64)
shR = ini([1, 1, M, 1], np.int64)
shC = ini([1, 1, 1, M], np.int64)
sh11KK = ini([1, 1, K, K], np.int64)
pads0 = ini([0, 0, 0, 0, 0, 0, M - K, M - K], np.int64)

# ---- channel detection: marker (min positive count), shape (max ~ch0) -
counts = n("ReduceSum", ["input", ax23], SCH, F32, keepdims=1)
mc = n("Where", [n("Less", [counts, half], SCH, BOOL), BIG, counts], SCH, F32)
markerIdx = n("Reshape", [n("ArgMin", [mc], SS, I64, axis=1, keepdims=1), sh1],
              (1,), I64)
sc = n("Where", [chan0, zf32, counts], SCH, F32)
shapeIdx = n("Reshape", [n("ArgMax", [sc], SS, I64, axis=1, keepdims=1), sh1],
             (1,), I64)
chVm = n("Cast", [n("Equal", [arange10i, markerIdx], (10,), BOOL)], (10,), F32,
         to=F32)
chVs = n("Cast", [n("Equal", [arange10i, shapeIdx], (10,), BOOL)], (10,), F32,
         to=F32)
Fp1 = n("Reshape", [n("Add", [n("Cast", [markerIdx], (1,), F16, to=F16), oneh],
                      (1,), F16), sh1111], SS, F16)

# ---- marker bbox corners from occupancy einsums (no 30x30 plane) ------
mrow = n("Reshape", [n("Einsum", [chVm, "input"], (1, M), F32,
         equation="k,bkrc->br"), shR], SR, F32)
mcol = n("Reshape", [n("Einsum", [chVm, "input"], (1, M), F32,
         equation="k,bkrc->bc"), shC], SC, F32)
occR = n("Cast", [n("Greater", [mrow, half], SR, BOOL)], SR, F16, to=F16)
occC = n("Cast", [n("Greater", [mcol, half], SC, BOOL)], SC, F16, to=F16)
r1 = n("ReduceMax", [n("Mul", [occR, iotaR], SR, F16)], SS, F16, axes=[2],
       keepdims=1)
r0 = n("Sub", [c29h, n("ReduceMax", [n("Mul", [occR, n("Sub", [c29h, iotaR],
       SR, F16)], SR, F16)], SS, F16, axes=[2], keepdims=1)], SS, F16)
c1 = n("ReduceMax", [n("Mul", [occC, iotaC], SC, F16)], SS, F16, axes=[3],
       keepdims=1)
c0 = n("Sub", [c29h, n("ReduceMax", [n("Mul", [occC, n("Sub", [c29h, iotaC],
       SC, F16)], SC, F16)], SS, F16, axes=[3], keepdims=1)], SS, F16)
Hi = n("Sub", [n("Sub", [r1, r0], SS, F16), oneh], SS, F16)
Wi = n("Sub", [n("Sub", [c1, c0], SS, F16), oneh], SS, F16)

# ---- row crop via einsum (shape channel + row select, no 30x30 plane) -
startR = n("Add", [n("Reshape", [r0, sh1], (1,), F16), oneh], (1,), F16)
startC = n("Add", [n("Reshape", [c0, sh1], (1,), F16), oneh], (1,), F16)
tgtR = n("Add", [iotaKk1, startR], (K, 1), F16)
Sr = n("Cast", [n("Equal", [arow, tgtR], (K, M), BOOL)], (K, M), F32, to=F32)
step1 = n("Einsum", [chVs, "input", Sr], (1, K, M), F32, equation="k,bkrc,ir->bic")
step1b = n("Greater", [step1, half], (1, K, M), BOOL)

# ---- col crop via clamped Gather -> shifted shape at KxK -------------
startCi = n("Cast", [startC], (1,), I64, to=I64)
idxC = n("Min", [n("Add", [iotaKi, startCi], (K,), I64), c29i], (K,), I64)
shifted = n("Reshape", [n("Gather", [step1b, idxC], (1, K, K), BOOL, axis=2),
            sh11KK], (1, 1, K, K), BOOL)

# ---- interior mask + recolour to color+1 plane -----------------------
inR = n("Less", [iotaKr, Hi], (1, 1, K, 1), BOOL)
inC = n("Less", [iotaKc, Wi], (1, 1, 1, K), BOOL)
inIn = n("And", [inR, inC], (1, 1, K, K), BOOL)
inner = n("Where", [shifted, Fp1, oneh], (1, 1, K, K), F16)
V = n("Where", [inIn, inner, zeroh], (1, 1, K, K), F16)
Vpad = n("Pad", [V, pads0], (1, 1, M, M), F16)
n("Equal", [Vpad, pal1], (1, 10, M, M), BOOL, out="output")

graph = H.make_graph(
    nodes, "task088",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, M, M))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, M, M))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task088_frameinterior.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task088_frameinterior.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task088.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            exp = onehot(ex["output"])
            if not ((out.astype(np.float32) > 0.0) == (exp > 0.0)).all():
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task088_frameinterior.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()

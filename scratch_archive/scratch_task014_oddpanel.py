"""task014: extract the odd panel (numpy-verified 266/266). Input
(up to 25x25) holds several blank-separated panels; exactly two
nonzero colors, a majority and a minority. Output = the bounding box
of the MINORITY color, moved to the origin (dynamic output size up
to 17x18).

Golf vs banked (24123): all at 30x30, NO Pad/einsum (the output
canvas is 30x30 and the panel sits at the origin). Minority CHANNEL
= ArgMin of masked per-channel counts; its plane = Gather(input,
oddIdx, axis=1) (one cheap read, no (1,10,30,30) multiply). bbox of
that plane; shift to origin by two index-offset Gathers on the bool
mask; re-one-hot with channel-0 for the panel's empty cells.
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


pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
chan0 = ini((np.arange(10) == 0).reshape(1, 10, 1, 1), np.bool_)
BIG = ini(np.float32(9e9).reshape(1, 1, 1, 1), np.float32)
half = ini(np.float32(0.5), np.float32)
oneh = ini(np.float16(1.0), np.float16)
zeroh = ini(np.float16(0.0), np.float16)
halfh = ini(np.float16(0.5), np.float16)
c29h = ini(np.float16(M - 1.0), np.float16)
iotaR = ini(np.arange(M, dtype=np.float16).reshape(1, 1, M, 1), np.float16)
iotaC = ini(np.arange(M, dtype=np.float16).reshape(1, 1, 1, M), np.float16)
iotaRi = ini(np.arange(M, dtype=np.int64), np.int64)
c29i = ini(np.int64(M - 1), np.int64)
sh1 = ini([1], np.int64)
sh1111 = ini([1, 1, 1, 1], np.int64)
ax23 = ini([2, 3], np.int64)

S = (1, 1, M, M)
SS = (1, 1, 1, 1)
SR = (1, 1, M, 1)
SC = (1, 1, 1, M)
SCH = (1, 10, 1, 1)

# minority nonzero color = ArgMin of masked per-channel counts
counts = n("ReduceSum", ["input", ax23], SCH, F32, keepdims=1)
excl = n("Or", [chan0, n("Less", [counts, half], SCH, BOOL)], SCH, BOOL)
mcount = n("Where", [excl, BIG, counts], SCH, F32)
oddIdx = n("Reshape", [n("ArgMin", [mcount], (1, 1, 1, 1), I64, axis=1,
                         keepdims=1), sh1], (1,), I64)
oddval1h = n("Reshape", [n("Add", [n("Cast", [oddIdx], (1,), F16, to=F16),
                                   oneh], (1,), F16), sh1111], SS, F16)

# the minority color's plane, straight from the input (no big multiply)
oddMaskf = n("Gather", ["input", oddIdx], S, F32, axis=1)
oddMaskb = n("Greater", [oddMaskf, half], S, BOOL)

# bbox of the minority color (reductions on the f32 plane)
rowAny = n("ReduceMax", [oddMaskf], SR, F32, axes=[3], keepdims=1)
colAny = n("ReduceMax", [oddMaskf], SC, F32, axes=[2], keepdims=1)
rowAnyh = n("Cast", [rowAny], SR, F16, to=F16)
colAnyh = n("Cast", [colAny], SC, F16, to=F16)
r1 = n("ReduceMax", [n("Mul", [rowAnyh, iotaR], SR, F16)], SS, F16,
       axes=[2], keepdims=1)
r0 = n("Sub", [c29h, n("ReduceMax", [n("Mul", [rowAnyh,
       n("Sub", [c29h, iotaR], SR, F16)], SR, F16)], SS, F16,
       axes=[2], keepdims=1)], SS, F16)
c1 = n("ReduceMax", [n("Mul", [colAnyh, iotaC], SC, F16)], SS, F16,
       axes=[3], keepdims=1)
c0 = n("Sub", [c29h, n("ReduceMax", [n("Mul", [colAnyh,
       n("Sub", [c29h, iotaC], SC, F16)], SC, F16)], SS, F16,
       axes=[3], keepdims=1)], SS, F16)

# shift the bbox to the origin via index-offset Gathers
r0i = n("Reshape", [n("Cast", [r0], SS, I64, to=I64), sh1], (1,), I64)
c0i = n("Reshape", [n("Cast", [c0], SS, I64, to=I64), sh1], (1,), I64)
idxR = n("Min", [n("Add", [iotaRi, r0i], (M,), I64), c29i], (M,), I64)
idxC = n("Min", [n("Add", [iotaRi, c0i], (M,), I64), c29i], (M,), I64)
Gr = n("Gather", [oddMaskb, idxR], S, BOOL, axis=2)
oddShift = n("Gather", [Gr, idxC], S, BOOL, axis=3)

# panel region [0..r1-r0] x [0..c1-c0]
inR = n("LessOrEqual", [iotaR, n("Sub", [r1, r0], SS, F16)], SR, BOOL)
inC = n("LessOrEqual", [iotaC, n("Sub", [c1, c0], SS, F16)], SC, BOOL)
inPanel = n("And", [inR, inC], S, BOOL)
oddIn = n("And", [oddShift, inPanel], S, BOOL)

Vpanel = n("Where", [oddIn, oddval1h,
                     n("Where", [inPanel, oneh, zeroh], S, F16)], S, F16)
n("Equal", [Vpanel, pal1], (1, 10, M, M), BOOL, out="output")

graph = H.make_graph(
    nodes, "task014",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, M, M))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, M, M))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task014_oddpanel.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task014_oddpanel.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task014.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task014_oddpanel.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()

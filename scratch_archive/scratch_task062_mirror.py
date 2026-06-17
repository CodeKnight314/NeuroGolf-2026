"""task062: edge-mirror stamping (numpy-verified 267/267). 10x10;
one shape (color A) + 2-marks on one side (sharing the adjacent
edge); output = bg 3 + (shape UNION its reflection across the shared
edge) painted A; 2s are consumed by the reflection.

Golf vs banked (26096): 10-frame V1 einsum; orientation via ONE
(4,1,3,3) neighbor-delta Conv (which side of the 2s the shape sits);
reflection = ONE clamped dynamic Gather (idx = t - iota) per axis,
blended by the orientation flag; t = 2*line -/+ 1 in i64 scalar
algebra. Mostly the 30x30 Pad left as cost.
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
N = 10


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


E10 = ini(np.eye(N, 30, dtype=np.float32))
ar1_10 = ini(np.arange(1, 11, dtype=np.float32))
onex = ini([1.0])
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
WN = np.zeros((4, 1, 3, 3), np.float16)
WN[0, 0, 0, 1] = 1   # A above the 2
WN[1, 0, 2, 1] = 1   # A below
WN[2, 0, 1, 0] = 1   # A left
WN[3, 0, 1, 2] = 1   # A right
wn = ini(WN, np.float16)
halfh = ini(np.float16(0.5), np.float16)
c15h = ini(np.float16(1.5), np.float16)
oneh = ini(np.float16(1.0), np.float16)
c3h = ini(np.float16(3.0), np.float16)
c4h = ini(np.float16(4.0), np.float16)
zeroi = ini(np.int64(0), np.int64)
onei = ini(np.int64(1), np.int64)
twoi = ini(np.int64(2), np.int64)
c9i = ini(np.int64(9), np.int64)
ar10i = ini(np.arange(N, dtype=np.int64), np.int64)
sh10 = ini([10], np.int64)
ax23 = ini([2, 3], np.int64)
pad30 = ini([0, 0, 0, 0, 0, 0, 20, 20], np.int64)
iotaRf = ini(np.arange(N, dtype=np.float16).reshape(1, 1, N, 1),
             np.float16)
iotaCf = ini(np.arange(N, dtype=np.float16).reshape(1, 1, 1, N),
             np.float16)

S1 = (1, 1, N, N)

V = n("Einsum", [E10, "input", E10, ar1_10, onex], S1,
      equation="ih,bchw,jw,c,x->bxij")
Vh = n("Cast", [V], S1, F16, to=F16)

twob = n("Equal", [Vh, c3h], S1, BOOL)
two16 = n("Cast", [twob], S1, F16, to=F16)
Ab = n("And", [n("Greater", [Vh, c15h], S1, BOOL),
               n("Not", [twob], S1, BOOL)], S1, BOOL)
A16 = n("Cast", [Ab], S1, F16, to=F16)
av1 = n("ReduceMax", [n("Mul", [Vh, A16], S1, F16)], (), F16,
        keepdims=0)

nbr = n("Conv", [A16, wn], (1, 4, N, N), F16, pads=[1, 1, 1, 1])
flags = n("ReduceMax", [n("Mul", [nbr, two16], (1, 4, N, N), F16)],
          (1, 4, 1, 1), F16, axes=[2, 3], keepdims=1)
fl = n("Reshape", [flags, ini([4], np.int64)], (4,), F16)


def flag(i):
    return n("Gather", [fl, ini([i], np.int64)], (1,), F16, axis=0)


upf, dnf, lff, rtf = flag(0), flag(1), flag(2), flag(3)
vertf = n("Min", [n("Add", [upf, dnf], (1,), F16), oneh], (1,), F16)


def firsti(axes, shape):
    red = n("ReduceMax", [two16], shape, F16, axes=axes, keepdims=1)
    flat = n("Reshape", [red, sh10], (N,), F16)
    return n("ArgMax", [flat], (1,), I64, axis=0, keepdims=1)


r2i = firsti([3], (1, 1, N, 1))
c2i = firsti([2], (1, 1, 1, N))


def tline(p2i, posf):
    # t = 2*p2 - 1 if shape on the negative side else 2*p2 + 1
    base = n("Sub", [n("Mul", [p2i, twoi], (1,), I64), onei], (1,), I64)
    # posf = shape on negative side (up/left) -> keep -1; else +2
    neg = n("Cast", [n("Greater", [posf, halfh], (1,), BOOL)], (1,),
            I64, to=7)
    return n("Add", [base, n("Mul", [n("Sub", [onei, neg], (1,), I64),
                                     twoi], (1,), I64)], (1,), I64)


tv = tline(r2i, upf)
th = tline(c2i, lff)


def reflect(t_, axis, iota, vshape):
    raw = n("Sub", [t_, ar10i], (N,), I64)
    idx = n("Min", [n("Max", [raw, zeroi], (N,), I64), c9i], (N,), I64)
    G = n("Gather", [A16, idx], S1, F16, axis=axis)
    tf = n("Cast", [t_], (1,), F16, to=F16)
    ok = n("And", [n("GreaterOrEqual", [tf, iota], vshape, BOOL),
                   n("LessOrEqual", [n("Sub", [tf, c9h_], (1,), F16),
                                     iota], vshape, BOOL)],
           vshape, BOOL)
    ok16 = n("Cast", [ok], vshape, F16, to=F16)
    return n("Mul", [G, ok16], S1, F16)


c9h_ = ini(np.float16(9.0), np.float16)
refV = reflect(tv, 2, iotaRf, (1, 1, N, 1))
refH = reflect(th, 3, iotaCf, (1, 1, 1, N))
ref = n("Add", [n("Mul", [refV, vertf], S1, F16),
                n("Mul", [refH, n("Sub", [oneh, vertf], (1,), F16)],
                  S1, F16)], S1, F16)
union = n("Greater", [n("Max", [A16, ref], S1, F16), halfh], S1, BOOL)
VO = n("Where", [union, av1, c4h], S1, F16)
VOp = n("Pad", [VO, pad30], (1, 1, 30, 30), F16)
n("Equal", [VOp, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task062",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task062_mirror.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task062_mirror.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task062.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task062_mirror.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()

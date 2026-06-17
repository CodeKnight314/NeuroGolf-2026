"""task242: 16x16 H+V mirror-symmetric grid with a 3x3 hole of 0s; output =
the missing 3x3, recovered from the H-mirror (cols 15-c, flipped), or the
V-mirror when the hole straddles the center columns (c0 in {6,7}).
Verified 266/266.

Tiny net (~2K): hole bbox from ch0-slice profiles (the only in-grid zeros);
source start = Where(Hok, (r0, 13-c0), (13-r0, c0)); one 3-axis Slice
(1,10,3,3); chiota Conv; both flips via const [2,1,0] Gathers + Where;
Equal at 3x3 + free bool-Pad.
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


s000 = ini([0, 0, 0], np.int64); e1616 = ini([1, 16, 16], np.int64)
ax123 = ini([1, 2, 3], np.int64)
c13 = ini([13.0]); c55 = ini([5.5]); c75 = ini([7.5])
sh1 = ini([1], np.int64)
ext1033 = ini([10, 3, 3], np.int64)
zi = ini([0], np.int64)
rev3 = ini([2, 1, 0], np.int64)
chiW = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
padsb = ini([0, 0, 0, 0, 0, 0, 27, 27], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

z16 = n("Slice", ["input", s000, e1616, ax123], (1, 1, 16, 16))
rprof = n("ReduceMax", [z16], (1, 1, 16, 1), axes=[3], keepdims=1)
cprof = n("ReduceMax", [z16], (1, 1, 1, 16), axes=[2], keepdims=1)
r0 = n("ArgMax", [rprof], (1, 1, 1, 1), I64, axis=2, keepdims=1)
c0 = n("ArgMax", [cprof], (1, 1, 1, 1), I64, axis=3, keepdims=1)
r0f = n("Cast", [r0], (1, 1, 1, 1), to=F32)
c0f = n("Cast", [c0], (1, 1, 1, 1), to=F32)
# Hok = NOT (5.5 < c0 < 7.5+...) i.e. c0 in {6,7} -> use V-mirror
gt = n("Greater", [c0f, c55], (1, 1, 1, 1), BOOL)
lt = n("Less", [c0f, c75], (1, 1, 1, 1), BOOL)
mid = n("And", [gt, lt], (1, 1, 1, 1), BOOL)
Hok = n("Not", [mid], (1, 1, 1, 1), BOOL)
r0m = n("Sub", [c13, r0f], (1, 1, 1, 1))
c0m = n("Sub", [c13, c0f], (1, 1, 1, 1))
sr = n("Where", [Hok, r0f, r0m], (1, 1, 1, 1))
sc = n("Where", [Hok, c0m, c0f], (1, 1, 1, 1))


def i1(x):
    return n("Reshape", [n("Cast", [x], (1, 1, 1, 1), I64, to=I64), sh1],
             (1,), I64)


st = n("Concat", [zi, i1(sr), i1(sc)], (3,), I64, axis=0)
en = n("Add", [st, ext1033], (3,), I64)
crop = n("Slice", ["input", st, en, ax123], (1, 10, 3, 3))
Vf = n("Conv", [crop, chiW], (1, 1, 3, 3))
V = n("Cast", [Vf], (1, 1, 3, 3), F16, to=F16)
FH = n("Gather", [V, rev3], (1, 1, 3, 3), F16, axis=3)
FV = n("Gather", [V, rev3], (1, 1, 3, 3), F16, axis=2)
Vp = n("Where", [Hok, FH, FV], (1, 1, 3, 3), F16)
eq = n("Equal", [Vp, pal], (1, 10, 3, 3), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task242",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task242_mirrorpatch.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task242_mirrorpatch.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task242.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task242_mirrorpatch.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

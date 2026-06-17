"""task400: 24x24 H+V mirror-symmetric grid; a SOLID 5x5 block of 1s was
stamped over it; output = the 5x5 content that belongs there, from the
H-mirror (flipped) or V-mirror when the stamp straddles center columns.
Verified 266/266.

KEY INSIGHT (prior passes missed it): the anomaly is a solid 1-block, so
detection is Conv(input, ch1-selecting ones (1,10,5,5)) on the FREE input
read — value 25 is the unique global max, so plain profile ArgMaxes locate
it, no Equal plane. Everything else is the task242 patch machinery: scalar
Wheres for the mirror source, ONE 3-axis Slice, chiota Conv, const-reversal
Gathers + Where, Equal at 5x5 + free bool-Pad.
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


W5 = np.zeros((1, 10, 5, 5), np.float32)
W5[0, 1] = 1.0
W5i = ini(W5)
c19 = ini([19.0]); c74 = ini([7.4]); c116 = ini([11.6])
sh1 = ini([1], np.int64)
ext1055 = ini([10, 5, 5], np.int64)
zi = ini([0], np.int64)
ax123 = ini([1, 2, 3], np.int64)
rev5 = ini([4, 3, 2, 1, 0], np.int64)
chiW = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
padsb = ini([0, 0, 0, 0, 0, 0, 25, 25], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

cv = n("Conv", ["input", W5i], (1, 1, 26, 26))
rprof = n("ReduceMax", [cv], (1, 1, 26, 1), axes=[3], keepdims=1)
cprof = n("ReduceMax", [cv], (1, 1, 1, 26), axes=[2], keepdims=1)
r0 = n("ArgMax", [rprof], (1, 1, 1, 1), I64, axis=2, keepdims=1)
c0 = n("ArgMax", [cprof], (1, 1, 1, 1), I64, axis=3, keepdims=1)
r0f = n("Cast", [r0], (1, 1, 1, 1), to=F32)
c0f = n("Cast", [c0], (1, 1, 1, 1), to=F32)
gt = n("Greater", [c0f, c74], (1, 1, 1, 1), BOOL)
lt = n("Less", [c0f, c116], (1, 1, 1, 1), BOOL)
mid = n("And", [gt, lt], (1, 1, 1, 1), BOOL)
Hok = n("Not", [mid], (1, 1, 1, 1), BOOL)
r0m = n("Sub", [c19, r0f], (1, 1, 1, 1))
c0m = n("Sub", [c19, c0f], (1, 1, 1, 1))
sr = n("Where", [Hok, r0f, r0m], (1, 1, 1, 1))
sc = n("Where", [Hok, c0m, c0f], (1, 1, 1, 1))


def i1(x):
    return n("Reshape", [n("Cast", [x], (1, 1, 1, 1), I64, to=I64), sh1],
             (1,), I64)


st = n("Concat", [zi, i1(sr), i1(sc)], (3,), I64, axis=0)
en = n("Add", [st, ext1055], (3,), I64)
crop = n("Slice", ["input", st, en, ax123], (1, 10, 5, 5))
Vf = n("Conv", [crop, chiW], (1, 1, 5, 5))
V = n("Cast", [Vf], (1, 1, 5, 5), F16, to=F16)
FH = n("Gather", [V, rev5], (1, 1, 5, 5), F16, axis=3)
FV = n("Gather", [V, rev5], (1, 1, 5, 5), F16, axis=2)
Vp = n("Where", [Hok, FH, FV], (1, 1, 5, 5), F16)
eq = n("Equal", [Vp, pal], (1, 10, 5, 5), BOOL)
n("Pad", [eq, padsb], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task400",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task400_symrestore.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task400_symrestore.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task400.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task400_symrestore.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

"""task335: one 8-cell, one 2-cell; draw an L of 4s — vertical in the 8's
column from (exclusive) the 8 to the 2's row, then horizontal along the 2's
row to (exclusive) the 2. Direction-agnostic. Verified 266/266.

between(x; a,b) = (x-a)(x-b) <= 0 handles both directions with no Min/Max
or branches; exclusivity = And(Not(Equal(x, a))). All 1-D until the two
And-planes; Or; free Where(path, 4-onehot, input). No sentinels needed
(the path never leaves the grid).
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


i8 = ini([8], np.int64); i2 = ini([2], np.int64)
iKr = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 30, 1))
iKc = ini(np.arange(30, dtype=np.float32).reshape(1, 1, 1, 30))
zf = ini([0.0])
oh4 = ini(np.eye(10, dtype=np.float32)[4].reshape(1, 10, 1, 1))

rprof = n("ReduceMax", ["input"], (1, 10, 30, 1), axes=[3], keepdims=1)
cprof = n("ReduceMax", ["input"], (1, 10, 1, 30), axes=[2], keepdims=1)
rA = n("ArgMax", [rprof], (1, 10, 1, 1), I64, axis=2, keepdims=1)
cA = n("ArgMax", [cprof], (1, 10, 1, 1), I64, axis=3, keepdims=1)
rAf = n("Cast", [rA], (1, 10, 1, 1), to=F32)
cAf = n("Cast", [cA], (1, 10, 1, 1), to=F32)
r8 = n("Gather", [rAf, i8], (1, 1, 1, 1), axis=1)
c8 = n("Gather", [cAf, i8], (1, 1, 1, 1), axis=1)
r2 = n("Gather", [rAf, i2], (1, 1, 1, 1), axis=1)
c2 = n("Gather", [cAf, i2], (1, 1, 1, 1), axis=1)

vq = n("Mul", [n("Sub", [iKr, r8], (1, 1, 30, 1)),
               n("Sub", [iKr, r2], (1, 1, 30, 1))], (1, 1, 30, 1))
vb0 = n("LessOrEqual", [vq, zf], (1, 1, 30, 1), BOOL)
vne = n("Not", [n("Equal", [iKr, r8], (1, 1, 30, 1), BOOL)], (1, 1, 30, 1),
        BOOL)
vb = n("And", [vb0, vne], (1, 1, 30, 1), BOOL)
hc = n("Mul", [n("Sub", [iKc, c8], (1, 1, 1, 30)),
               n("Sub", [iKc, c2], (1, 1, 1, 30))], (1, 1, 1, 30))
hb0 = n("LessOrEqual", [hc, zf], (1, 1, 1, 30), BOOL)
hne = n("Not", [n("Equal", [iKc, c2], (1, 1, 1, 30), BOOL)], (1, 1, 1, 30),
        BOOL)
hb = n("And", [hb0, hne], (1, 1, 1, 30), BOOL)
c8b = n("Equal", [iKc, c8], (1, 1, 1, 30), BOOL)
r2b = n("Equal", [iKr, r2], (1, 1, 30, 1), BOOL)
vm = n("And", [vb, c8b], (1, 1, 30, 30), BOOL)
hm = n("And", [r2b, hb], (1, 1, 30, 30), BOOL)
path = n("Or", [vm, hm], (1, 1, 30, 30), BOOL)
n("Where", [path, oh4, "input"], (1, 10, 30, 30), out="output")

graph = H.make_graph(
    nodes, "task335",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.FLOAT, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task335_lpath.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task335_lpath.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task335.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task335_lpath.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

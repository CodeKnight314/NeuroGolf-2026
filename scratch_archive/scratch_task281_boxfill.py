"""task281: fg bbox -> rect, border = majority color, interior =
minority color, 0 elsewhere (rule = banked model, replicated exactly:
colors counted over channels 1-7,9; bbox over ALL nonzero incl 8).

Golf vs banked (70655): scalar color VALUES (sum of arange x one-hot)
times border/interior masks + pal-Equal assembly — replaces three
(1,10,30,30) bool tail planes (27K) and f16 cast chains.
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
N = 30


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


arangeW = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
onesW = ini(np.ones((1, 10, 1, 1), np.float32))
arange10 = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
maskch = ini(np.array([0, 1, 1, 1, 1, 1, 1, 1, 0, 1],
                      np.float32).reshape(1, 10, 1, 1))
zerof = ini(np.float32(0.0))
twof = ini(np.float32(2.0))
halff = ini(np.float32(0.5))
i29 = ini(np.int64(29), np.int64)
i1 = ini(np.int64(1), np.int64)
off30 = ini(np.arange(N, dtype=np.int64), np.int64)
rev30 = ini(np.arange(N - 1, -1, -1, dtype=np.int64), np.int64)
sh30 = ini([30], np.int64)
shr = ini([1, 1, 30, 1], np.int64)
shc = ini([1, 1, 1, 30], np.int64)
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)

V = n("Conv", ["input", arangeW], (1, 1, N, N))
Occ = n("Conv", ["input", onesW], (1, 1, N, N))
Occh = n("Cast", [Occ], (1, 1, N, N), F16, to=F16)

rowa0 = n("Reshape", [n("ReduceMax", [V], (1, 1, N, 1), F32, axes=[3],
                        keepdims=1), sh30], (N,), F32)
cola0 = n("Reshape", [n("ReduceMax", [V], (1, 1, 1, N), F32, axes=[2],
                        keepdims=1), sh30], (N,), F32)
rowa = n("Cast", [n("Greater", [rowa0, halff], (N,), BOOL)], (N,),
         F32, to=F32)
cola = n("Cast", [n("Greater", [cola0, halff], (N,), BOOL)], (N,),
         F32, to=F32)
y0 = n("ArgMax", [rowa], (1,), I64, axis=0, keepdims=1)
x0 = n("ArgMax", [cola], (1,), I64, axis=0, keepdims=1)
rowr = n("Gather", [rowa, rev30], (N,), F32, axis=0)
colr = n("Gather", [cola, rev30], (N,), F32, axis=0)
y1 = n("Sub", [i29, n("ArgMax", [rowr], (1,), I64, axis=0,
               keepdims=1)], (1,), I64)
x1 = n("Sub", [i29, n("ArgMax", [colr], (1,), I64, axis=0,
               keepdims=1)], (1,), I64)


def lines(lo, hi):
    ge = n("GreaterOrEqual", [off30, lo], (N,), BOOL)
    le = n("LessOrEqual", [off30, hi], (N,), BOOL)
    inr = n("And", [ge, le], (N,), BOOL)
    e0 = n("Equal", [off30, lo], (N,), BOOL)
    e1 = n("Equal", [off30, hi], (N,), BOOL)
    edge = n("Or", [e0, e1], (N,), BOOL)
    return inr, edge


rin, redge = lines(y0, y1)
cin, cedge = lines(x0, x1)
rin2 = n("Reshape", [rin, shr], (1, 1, N, 1), BOOL)
cin2 = n("Reshape", [cin, shc], (1, 1, 1, N), BOOL)
re2 = n("Reshape", [redge, shr], (1, 1, N, 1), BOOL)
ce2 = n("Reshape", [cedge, shc], (1, 1, 1, N), BOOL)
rect = n("And", [rin2, cin2], (1, 1, N, N), BOOL)
edge2 = n("Or", [re2, ce2], (1, 1, N, N), BOOL)
border = n("And", [rect, edge2], (1, 1, N, N), BOOL)
interior = n("And", [rect, n("Not", [edge2], (1, 1, N, N), BOOL)],
             (1, 1, N, N), BOOL)

counts = n("ReduceSum", [n("Mul", [n("ReduceSum", ["input",
           ini([2, 3], np.int64)], (1, 10, 1, 1), F32, keepdims=1),
           maskch], (1, 10, 1, 1), F32)], (1, 10, 1, 1), F32,
           keepdims=1, noop_with_empty_axes=0)
# counts kept per-channel: redo properly
nodes.pop(); vinfo.pop(); cnt_ -= 1
pc = n("ReduceSum", ["input", ini([2, 3], np.int64)], (1, 10, 1, 1),
       F32, keepdims=1)
pcm = n("Mul", [pc, maskch], (1, 10, 1, 1), F32)
tot = n("ReduceSum", [pcm, ini([1], np.int64)], (1, 1, 1, 1), F32,
        keepdims=1)
mean = n("Div", [tot, twof], (1, 1, 1, 1), F32)
outb = n("Greater", [pcm, mean], (1, 10, 1, 1), BOOL)
posb = n("Greater", [pcm, zerof], (1, 10, 1, 1), BOOL)
lessb = n("Less", [pcm, mean], (1, 10, 1, 1), BOOL)
innb = n("And", [posb, lessb], (1, 10, 1, 1), BOOL)


def colorval(onehot_b):
    oh = n("Cast", [onehot_b], (1, 10, 1, 1), F32, to=F32)
    v = n("ReduceSum", [n("Mul", [oh, arange10], (1, 10, 1, 1), F32),
                        ini([1], np.int64)], (1, 1, 1, 1), F32,
          keepdims=1)
    return n("Cast", [v], (1, 1, 1, 1), F16, to=F16)


outv = colorval(outb)
innv = colorval(innb)
b16 = n("Cast", [border], (1, 1, N, N), F16, to=F16)
i16 = n("Cast", [interior], (1, 1, N, N), F16, to=F16)
vb = n("Mul", [b16, outv], (1, 1, N, N), F16)
vi = n("Mul", [i16, innv], (1, 1, N, N), F16)
V2 = n("Add", [vb, vi], (1, 1, N, N), F16)
V3 = n("Add", [V2, Occh], (1, 1, N, N), F16)
n("Equal", [V3, pal1], (1, 10, N, N), BOOL, out="output")

graph = H.make_graph(
    nodes, "task281",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task281_boxfill.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task281_boxfill.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task281.json"))
    bad = tot_ = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot_ += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot_-bad}/{tot_}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task281_boxfill.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()

"""task237 v3: dot hooks right-then-down (5146 -> ~3.8K).
Same broadcast-Greater output as v2; three cuts:
- B = Mul(sgn (1,10,1,1), colN) with the NaN-Where folded BEFORE the
  Mul at (1,1,1,30) (kills the const-Mul 600B + 600B Where pair);
- whole thr/lastdot vector chain in f16 4-D (MaxPool f16 OK), color
  table f16, bool reshapes instead of float reshapes;
- occupancy via ReduceMax axes-attribute keepdims=1 (no reshape).
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
I32 = TP.INT32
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


chio = ini(np.arange(10, dtype=np.float32))
nz10 = ini([0.0] + [1.0] * 9)
i30 = ini(np.arange(30, dtype=np.float32))
iotah4 = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 30, 1),
             np.float16)
iotaCh = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30),
             np.float16)
chiotah = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
              np.float16)
sgnh = ini(np.where(np.arange(10) == 0, 1.0, -1.0)
           .astype(np.float16).reshape(1, 10, 1, 1), np.float16)
e0b = ini((np.arange(10) == 0).reshape(1, 10, 1, 1), bool)
zedh = ini([0.0], np.float16)
chalf = ini([0.5])
c1h = ini([1.0], np.float16)
m1h = ini([-1.0], np.float16)
c99h = ini([99.0], np.float16)
halfh = ini([0.5], np.float16)
nanh = ini([np.nan], np.float16)
sh4 = ini([1, 1, 30, 1], np.int64)
ax0 = ini([0], np.int64)

rowcol = n("Einsum", ["input", chio], (30,), equation="bchw,c->h")
rowcolh = n("Cast", [rowcol], (30,), F16, to=F16)
table = n("Concat", [zedh, rowcolh], (31,), F16, axis=0)
dotb = n("Greater", [rowcol, chalf], (30,), BOOL)
dotb4 = n("Reshape", [dotb, sh4], (1, 1, 30, 1), BOOL)
dotcol = n("Einsum", ["input", nz10, i30], (30,), equation="bchw,c,w->h")
dotcolh = n("Cast", [dotcol], (30,), F16, to=F16)
dotcol4 = n("Reshape", [dotcolh, sh4], (1, 1, 30, 1), F16)
occr = n("ReduceMax", ["input"], (1, 1, 30, 1), axes=[0, 1, 3],
         keepdims=1)
rocb = n("Greater", [occr, chalf], (1, 1, 30, 1), BOOL)
occc = n("ReduceMax", ["input"], (30,), axes=[0, 1, 2], keepdims=0)
Wn = n("ReduceSum", [occc, ax0], (1,), keepdims=1)
Wh = n("Cast", [Wn], (1,), F16, to=F16)
W1h = n("Sub", [Wh, c1h], (1,), F16)

ld0 = n("Where", [dotb4, iotah4, m1h], (1, 1, 30, 1), F16)
ld = n("MaxPool", [ld0], (1, 1, 30, 1), F16, kernel_shape=[30, 1],
       pads=[29, 0, 0, 0])
hasd = n("GreaterOrEqual", [ld, zedh], (1, 1, 30, 1), BOOL)
idx = n("Cast", [n("Add", [ld, c1h], (1, 1, 30, 1), F16)],
        (1, 1, 30, 1), I32, to=I32)
V4h = n("Gather", [table, idx], (1, 1, 30, 1), F16, axis=0)

thr1 = n("Where", [hasd, W1h, c99h], (1, 1, 30, 1), F16)
thr2 = n("Where", [dotb4, dotcol4, thr1], (1, 1, 30, 1), F16)
thr = n("Where", [rocb, thr2, nanh], (1, 1, 30, 1), F16)
thrG = n("Sub", [halfh, thr], (1, 1, 30, 1), F16)

chm = n("Equal", [chiotah, V4h], (1, 10, 30, 1), BOOL)
A1 = n("Where", [chm, thrG, nanh], (1, 10, 30, 1), F16)
A = n("Where", [e0b, thr, A1], (1, 10, 30, 1), F16)

cgeb = n("GreaterOrEqual", [iotaCh, Wh], (1, 1, 1, 30), BOOL)
colN = n("Where", [cgeb, nanh, iotaCh], (1, 1, 1, 30), F16)
B = n("Mul", [sgnh, colN], (1, 10, 1, 30), F16)
n("Greater", [A, B], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task237",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task237_hooks2.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task237_hooks2.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task237.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task237_hooks2.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

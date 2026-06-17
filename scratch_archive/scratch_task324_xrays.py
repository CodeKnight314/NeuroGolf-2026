"""task324: seed X-rays over banded regions (numpy-verified 266/266).
Two region colors R1 (majority), R2; 2-3 seed cells in 2 seed colors.
Overlay O = the region color owning complete rows/cols (R1 preferred
if both qualify - partition case, either works); region under a seed
= O iff its row or col is O-complete (zero base cells) else base.
Every seed casts full diagonal X rays; each NON-SEED ray cell is
repainted with the seed color mapped to that cell's own color.

Golf vs banked (48670): V1-domain 20-frame; ray union via ONE Conv
with a 39x39 X-kernel (eye+anti-eye) over the seed plane (counts
seeds per diagonal, >0.5 = ray); structural region formula only for
the under-seed mapping; paint via cell-VALUE planes (non-seed cells'
region IS their value).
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
N = 20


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


E20 = ini(np.eye(N, 30, dtype=np.float32))
ar1_10 = ini(np.arange(1, 11, dtype=np.float32))
onex = ini([1.0])
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
XK = (np.eye(39) + np.eye(39)[::-1]).clip(0, 1).astype(np.float16)
xker = ini(XK.reshape(1, 1, 39, 39), np.float16)
zerof = ini(np.float32(0.0))
zeroh = ini(np.float16(0.0), np.float16)
halfh = ini(np.float16(0.5), np.float16)
oneh = ini(np.float16(1.0), np.float16)
sh10 = ini([10], np.int64)
ax23 = ini([2, 3], np.int64)
pad30 = ini([0, 0, 0, 0, 0, 0, 10, 10], np.int64)

S1 = (1, 1, N, N)
RS = (1, 1, N, 1)
CS = (1, 1, 1, N)

V = n("Einsum", [E20, "input", E20, ar1_10, onex], S1,
      equation="ih,bchw,jw,c,x->bxij")
Vh = n("Cast", [V], S1, F16, to=F16)

counts = n("Reshape", [n("ReduceSum", ["input", ax23], (1, 10, 1, 1),
                         F32, keepdims=1), sh10], (10,), F32)
r1idx = n("ArgMax", [counts], (1,), I64, axis=0, keepdims=1)
ar10i = ini(np.arange(10, dtype=np.int64), np.int64)
c2 = n("Where", [n("Equal", [ar10i, r1idx], (10,), BOOL), zerof,
                 counts], (10,), F32)
r2idx = n("ArgMax", [c2], (1,), I64, axis=0, keepdims=1)
R1v1 = n("Add", [n("Cast", [r1idx], (1,), F16, to=F16), oneh], (1,),
         F16)
R2v1 = n("Add", [n("Cast", [r2idx], (1,), F16, to=F16), oneh], (1,),
         F16)

isR1 = n("Equal", [Vh, R1v1], S1, BOOL)
isR2 = n("Equal", [Vh, R2v1], S1, BOOL)
ing = n("Greater", [Vh, zeroh], S1, BOOL)
seedb = n("And", [ing, n("Not", [n("Or", [isR1, isR2], S1, BOOL)],
                         S1, BOOL)], S1, BOOL)
seed16 = n("Cast", [seedb], S1, F16, to=F16)
isR1_16 = n("Cast", [isR1], S1, F16, to=F16)
isR2_16 = n("Cast", [isR2], S1, F16, to=F16)

# line flags: rowNoR1[r] = row r has zero R1 cells, etc.
def noflags(p16):
    rowb = n("Equal", [n("ReduceMax", [p16], RS, F16, axes=[3],
                         keepdims=1), zeroh], RS, BOOL)
    colb = n("Equal", [n("ReduceMax", [p16], CS, F16, axes=[2],
                         keepdims=1), zeroh], CS, BOOL)
    return rowb, colb


rowNoR1, colNoR1 = noflags(isR1_16)
rowNoR2, colNoR2 = noflags(isR2_16)

# in-grid line restriction: out-of-grid rows/cols have zero everything
rowingr = n("Greater", [n("ReduceMax", [Vh], RS, F16, axes=[3],
                          keepdims=1), zeroh], RS, BOOL)
colingr = n("Greater", [n("ReduceMax", [Vh], CS, F16, axes=[2],
                          keepdims=1), zeroh], CS, BOOL)

rowNoR1 = n("And", [rowNoR1, rowingr], RS, BOOL)
colNoR1 = n("And", [colNoR1, colingr], CS, BOOL)
rowNoR2 = n("And", [rowNoR2, rowingr], RS, BOOL)
colNoR2 = n("And", [colNoR2, colingr], CS, BOOL)


def anyb(rowb, colb):
    r16 = n("Cast", [rowb], RS, F16, to=F16)
    c16 = n("Cast", [colb], CS, F16, to=F16)
    mr = n("ReduceMax", [r16], (), F16, keepdims=0)
    mc = n("ReduceMax", [c16], (), F16, keepdims=0)
    return n("Greater", [n("Max", [mr, mc], (), F16), halfh], (), BOOL)


haslineR1 = anyb(rowNoR2, colNoR2)

# overlay-complete lines (zero BASE cells); f16 select (no bool Where)
hl16 = n("Cast", [haslineR1], (), F16, to=F16)
nhl16 = n("Sub", [oneh, hl16], (), F16)
rowOC16 = n("Add", [n("Mul", [n("Cast", [rowNoR2], RS, F16, to=F16),
                              hl16], RS, F16),
                    n("Mul", [n("Cast", [rowNoR1], RS, F16, to=F16),
                              nhl16], RS, F16)], RS, F16)
colOC16 = n("Add", [n("Mul", [n("Cast", [colNoR2], CS, F16, to=F16),
                              hl16], CS, F16),
                    n("Mul", [n("Cast", [colNoR1], CS, F16, to=F16),
                              nhl16], CS, F16)], CS, F16)
regO16 = n("Max", [rowOC16, colOC16], S1, F16)

seedV = n("Mul", [Vh, seed16], S1, F16)
mapO = n("ReduceMax", [n("Mul", [seedV, regO16], S1, F16)], (), F16,
         keepdims=0)
mapB = n("ReduceMax", [n("Mul", [seedV, n("Sub", [oneh, regO16], S1,
                                          F16)], S1, F16)], (), F16,
         keepdims=0)
# per-VALUE paint colors: R1 cells get mapO iff R1 is overlay
mapR1 = n("Where", [haslineR1, mapO, mapB], (), F16)
mapR2 = n("Where", [haslineR1, mapB, mapO], (), F16)

raycnt = n("Conv", [seed16, xker], S1, F16, pads=[19, 19, 19, 19])
rayb = n("Greater", [raycnt, halfh], S1, BOOL)

VO = n("Where", [n("And", [rayb, isR1], S1, BOOL), mapR1, Vh], S1, F16)
VO = n("Where", [n("And", [rayb, isR2], S1, BOOL), mapR2, VO], S1, F16)
VOp = n("Pad", [VO, pad30], (1, 1, 30, 30), F16)
n("Equal", [VOp, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task324",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task324_xrays.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task324_xrays.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task324.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task324_xrays.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()

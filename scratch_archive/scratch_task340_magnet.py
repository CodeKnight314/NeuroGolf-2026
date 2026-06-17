"""task340: color-magnet borders (numpy-verified 266/266). Framed box
(top/bottom/left/right borders each a solid color, corners 0);
interior dots fly to the border matching their color (top/bottom ->
same column, rows 1/H-2; left/right -> same row, cols 1/W-2); dots
with no matching border vanish. No landing collisions (probed).

Golf vs banked (49142): 20-frame einsum V1-plane; border colors via
double-Gather cell probes; per side: Equal(Vh, sidecolor) &
interior -> ReduceMax line flag -> And with landing-line vector ->
Where paint. Interior cleared via one Where(interior, 1, Vh).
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
zeroh = ini(np.float16(0.0), np.float16)
halfh = ini(np.float16(0.5), np.float16)
oneh = ini(np.float16(1.0), np.float16)
c19i = ini(np.int64(19), np.int64)
i0 = ini([0], np.int64)
i1 = ini([1], np.int64)
sh20 = ini([20], np.int64)
rev20 = ini(np.arange(N - 1, -1, -1, dtype=np.int64), np.int64)
iotaR = ini(np.arange(N, dtype=np.float16).reshape(1, 1, N, 1),
            np.float16)
iotaC = ini(np.arange(N, dtype=np.float16).reshape(1, 1, 1, N),
            np.float16)
pad30 = ini([0, 0, 0, 0, 0, 0, 10, 10], np.int64)

S1 = (1, 1, N, N)

V = n("Einsum", [E20, "input", E20, ar1_10, onex], S1,
      equation="ih,bchw,jw,c,x->bxij")
Vh = n("Cast", [V], S1, F16, to=F16)


def lastidx(axes):
    red = n("ReduceMax", [Vh], None, F16, axes=axes, keepdims=1)
    flat = n("Reshape", [red, sh20], (N,), F16)
    b16 = n("Cast", [n("Greater", [flat, halfh], (N,), BOOL)], (N,),
            F16, to=F16)
    gat = n("Gather", [b16, rev20], (N,), F16, axis=0)
    a1i = n("Sub", [c19i, n("ArgMax", [gat], (1,), I64, axis=0,
                            keepdims=1)], (1,), I64)
    return a1i, n("Cast", [a1i], (1,), F16, to=F16)


Hm1i, Hm1f = lastidx([3])
Wm1i, Wm1f = lastidx([2])


def cell(r, c):
    g1 = n("Gather", [Vh, r], (1, 1, 1, N), F16, axis=2)
    return n("Gather", [g1, c], (1, 1, 1, 1), F16, axis=3)


top1 = cell(i0, i1)
left1 = cell(i1, i0)
bot1 = cell(Hm1i, i1)
right1 = cell(i1, Wm1i)

rin = n("And", [n("GreaterOrEqual", [iotaR, oneh], (1, 1, N, 1), BOOL),
                n("Less", [iotaR, Hm1f], (1, 1, N, 1), BOOL)],
        (1, 1, N, 1), BOOL)
cin = n("And", [n("GreaterOrEqual", [iotaC, oneh], (1, 1, 1, N), BOOL),
                n("Less", [iotaC, Wm1f], (1, 1, 1, N), BOOL)],
        (1, 1, 1, N), BOOL)
interior = n("And", [rin, cin], S1, BOOL)
VO = n("Where", [interior, oneh, Vh], S1, F16)

Hm2f = n("Sub", [Hm1f, oneh], (1,), F16)
Wm2f = n("Sub", [Wm1f, oneh], (1,), F16)
row1b = n("Equal", [iotaR, oneh], (1, 1, N, 1), BOOL)
col1b = n("Equal", [iotaC, oneh], (1, 1, 1, N), BOOL)
rowHb = n("Equal", [iotaR, Hm2f], (1, 1, N, 1), BOOL)
colWb = n("Equal", [iotaC, Wm2f], (1, 1, 1, N), BOOL)

# (side color value, reduce axes, line mask, flag reshape shape)
for val1, axes, lineb, fshape in (
        (top1, [2], row1b, (1, 1, 1, N)),
        (bot1, [2], rowHb, (1, 1, 1, N)),
        (left1, [3], col1b, (1, 1, N, 1)),
        (right1, [3], colWb, (1, 1, N, 1))):
    eqb = n("And", [n("Equal", [Vh, val1], S1, BOOL), interior], S1,
            BOOL)
    eq16 = n("Cast", [eqb], S1, F16, to=F16)
    flag = n("ReduceMax", [eq16], fshape, F16, axes=axes, keepdims=1)
    flagb = n("Greater", [flag, halfh], fshape, BOOL)
    mask = n("And", [flagb, lineb], S1, BOOL)
    VO = n("Where", [mask, val1, VO], S1, F16)

VOp = n("Pad", [VO, pad30], (1, 1, 30, 30), F16)
n("Equal", [VOp, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task340",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task340_magnet.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task340_magnet.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task340.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task340_magnet.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()

"""task205: hidden-block row/col expansion (semantics = banked
109-node model, re-derived + numpy-verified). Full-noise grid hides a
near-uniform block; block color via uniform-3x3 anchor; pure rows/cols
= rows/cols holding a 6-run of block color -> bbox r0..r1 x c0..c1 =
output size; out(i,j) = minority color if row r0+i OR col c0+j holds a
minority cell (in-bbox, != block color) else block color.

Golf vs banked (68892): V1-domain (arange 1..10 conv) makes out-of-grid
= 0 so the H/W ReduceMax in-grid machinery, the w784 priority-ArgMax
anchor pick, and the value-10 out-fill all drop out (all anchors share
one color -> ReduceMax(anch*max3); pal1 Equal ignores 0). Anchor test
= Conv(V,ones3x3) == 9*MaxPool3x3(V) (verified 9-cell variant, exact
in f16: sums <= 90). 6-run flags via ReduceMax-then-Equal==6 (no full
run maps). Clamped shifted Gathers for local row/col minority lookup.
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


ar1_10 = ini(np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1))
ones33 = ini(np.ones((1, 1, 3, 3), np.float16), np.float16)
ones6v = ini(np.ones((1, 1, 6, 1), np.float16), np.float16)
ones6h = ini(np.ones((1, 1, 1, 6), np.float16), np.float16)
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
c9h = ini(np.float16(9.0), np.float16)
c6h = ini(np.float16(6.0), np.float16)
halfh = ini(np.float16(0.5), np.float16)
zeroh = ini(np.float16(0.0), np.float16)
rev = ini(np.arange(N - 1, -1, -1, dtype=np.int64), np.int64)
ar30i = ini(np.arange(N, dtype=np.int64), np.int64)
c29i = ini(np.int64(29), np.int64)
sh30 = ini([30], np.int64)
iotaR = ini(np.arange(N, dtype=np.float16).reshape(1, 1, N, 1),
            np.float16)
iotaC = ini(np.arange(N, dtype=np.float16).reshape(1, 1, 1, N),
            np.float16)

V = n("Conv", ["input", ar1_10], (1, 1, N, N))
Vh = n("Cast", [V], (1, 1, N, N), F16, to=F16)

# anchor: uniform 3x3 (sum == 9*max), out-of-grid windows give 0
maxp3 = n("MaxPool", [Vh], (1, 1, 28, 28), F16, kernel_shape=[3, 3])
sum3 = n("Conv", [Vh, ones33], (1, 1, 28, 28), F16)
mul9 = n("Mul", [maxp3, c9h], (1, 1, 28, 28), F16)
eqz = n("Equal", [sum3, mul9], (1, 1, 28, 28), BOOL)
bcplane = n("Where", [eqz, maxp3, zeroh], (1, 1, 28, 28), F16)
bc1 = n("ReduceMax", [bcplane], (), F16, keepdims=0)

eqb = n("Equal", [Vh, bc1], (1, 1, N, N), BOOL)
eqb16 = n("Cast", [eqb], (1, 1, N, N), F16, to=F16)

# pure rows/cols: 6-run of block color exists
convV = n("Conv", [eqb16, ones6v], (1, 1, 25, N), F16)
redc = n("ReduceMax", [convV], (1, 1, 1, N), F16, axes=[2], keepdims=1)
pcolb = n("Equal", [redc, c6h], (1, 1, 1, N), BOOL)
pcol16 = n("Cast", [pcolb], (1, 1, 1, N), F16, to=F16)
convH = n("Conv", [eqb16, ones6h], (1, 1, N, 25), F16)
redr = n("ReduceMax", [convH], (1, 1, N, 1), F16, axes=[3], keepdims=1)
prowb = n("Equal", [redr, c6h], (1, 1, N, 1), BOOL)
prow16 = n("Cast", [prowb], (1, 1, N, 1), F16, to=F16)


def extent(vec4):
    flat = n("Reshape", [vec4, sh30], (N,), F16)
    a0i = n("ArgMax", [flat], (1,), I64, axis=0, keepdims=1)
    a0f = n("Cast", [a0i], (1,), F16, to=F16)
    gat = n("Gather", [flat, rev], (N,), F16, axis=0)
    a1i = n("Sub", [c29i, n("ArgMax", [gat], (1,), I64, axis=0,
                            keepdims=1)], (1,), I64)
    a1f = n("Cast", [a1i], (1,), F16, to=F16)
    return a0i, a0f, a1f


r0i, r0f, r1f = extent(prow16)
c0i, c0f, c1f = extent(pcol16)

rowin = n("And", [n("GreaterOrEqual", [iotaR, r0f], (1, 1, N, 1), BOOL),
                  n("LessOrEqual", [iotaR, r1f], (1, 1, N, 1), BOOL)],
          (1, 1, N, 1), BOOL)
colin = n("And", [n("GreaterOrEqual", [iotaC, c0f], (1, 1, 1, N), BOOL),
                  n("LessOrEqual", [iotaC, c1f], (1, 1, 1, N), BOOL)],
          (1, 1, 1, N), BOOL)
bbox = n("And", [rowin, colin], (1, 1, N, N), BOOL)
mino = n("And", [bbox, n("Not", [eqb], (1, 1, N, N), BOOL)],
         (1, 1, N, N), BOOL)
mino16 = n("Cast", [mino], (1, 1, N, N), F16, to=F16)
mc1 = n("ReduceMax", [n("Mul", [mino16, Vh], (1, 1, N, N), F16)],
        (), F16, keepdims=0)

rowmin = n("ReduceMax", [mino16], (1, 1, N, 1), F16, axes=[3],
           keepdims=1)
colmin = n("ReduceMax", [mino16], (1, 1, 1, N), F16, axes=[2],
           keepdims=1)
idxr = n("Min", [n("Add", [ar30i, r0i], (N,), I64), c29i], (N,), I64)
idxc = n("Min", [n("Add", [ar30i, c0i], (N,), I64), c29i], (N,), I64)
rowsel = n("Gather", [rowmin, idxr], (1, 1, N, 1), F16, axis=2)
colsel = n("Gather", [colmin, idxc], (1, 1, 1, N), F16, axis=3)
orb = n("Or", [n("Greater", [rowsel, halfh], (1, 1, N, 1), BOOL),
               n("Greater", [colsel, halfh], (1, 1, 1, N), BOOL)],
        (1, 1, N, N), BOOL)
valgrid = n("Where", [orb, mc1, bc1], (1, 1, N, N), F16)

outr = n("LessOrEqual", [iotaR, n("Sub", [r1f, r0f], (1,), F16)],
         (1, 1, N, 1), BOOL)
outc = n("LessOrEqual", [iotaC, n("Sub", [c1f, c0f], (1,), F16)],
         (1, 1, 1, N), BOOL)
outb = n("And", [outr, outc], (1, 1, N, N), BOOL)
VO = n("Where", [outb, valgrid, zeroh], (1, 1, N, N), F16)
n("Equal", [VO, pal1], (1, 10, N, N), BOOL, out="output")

graph = H.make_graph(
    nodes, "task205",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task205_blockexpand.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task205_blockexpand.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task205.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task205_blockexpand.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()

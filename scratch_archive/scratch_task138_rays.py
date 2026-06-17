"""task138: four full lines (L/R cols, T/B rows) frame a rect; scattered
cells of each line's color become rays from their line to the farthest
such cell (per row/col); borders copy input; output = rect at origin.
266/266; no ray conflicts, distinct line colors (checked).

Per direction: ray = LessOrEqual(pos, ReduceMax(Where(M, posmask, -100)))
with signed-iota pos (negate to flip the inequality side) and the
interior restriction folded into the 1-D posmask (not a (23,23) And).
Assembly = 4-Where chain + border/NaN overlays; origin shift = two
clamped Gathers off a 1-px NaN-padded plane; Equal(chiota, G) is the
free output.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
I32 = TP.INT32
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


E26 = ini(np.eye(26, 30, dtype=np.float32))
nz10 = ini([0.0] + [1.0] * 9)
chio = ini(np.arange(10, dtype=np.float32))
chioh = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
            np.float16)
a23 = np.arange(26, dtype=np.float32)
iR16 = ini(a23.reshape(1, 26).astype(np.float16), np.float16)
nR16 = ini((-a23).reshape(1, 26).astype(np.float16), np.float16)
iC16 = ini(a23.reshape(26, 1).astype(np.float16), np.float16)
nC16 = ini((-a23).reshape(26, 1).astype(np.float16), np.float16)
i23r = ini(a23.reshape(1, 26))
i23c = ini(a23.reshape(26, 1))
iota30 = ini(np.arange(30, dtype=np.float32))
chalf = ini([0.5])
c1f = ini([1.0])
c26f = ini([26.0])
mneg = ini([-100.0], np.float16)
zeroh = ini([0.0], np.float16)
nanh = ini([np.nan], np.float16)
ax0v = ini([0], np.int64)
pads11 = ini([0, 0, 1, 1], np.int64)

VP = n("Einsum", [E26, "input", E26, chio], (26, 26),
       equation="ih,bchw,jw,c->ij")
VPh = n("Cast", [VP], (26, 26), F16, to=F16)

# extents + full-line positions
occr = n("Einsum", ["input"], (30,), equation="bchw->h")
occc = n("Einsum", ["input"], (30,), equation="bchw->w")
Hs = n("ReduceSum", [n("Cast", [n("Greater", [occr, chalf], (30,), BOOL)],
                       (30,), to=TP.FLOAT), ax0v], (1,), keepdims=1)
Ws = n("ReduceSum", [n("Cast", [n("Greater", [occc, chalf], (30,), BOOL)],
                       (30,), to=TP.FLOAT), ax0v], (1,), keepdims=1)
nzr = n("Einsum", ["input", nz10], (30,), equation="bchw,c->h")
nzc = n("Einsum", ["input", nz10], (30,), equation="bchw,c->w")
fullrf = n("Cast", [n("Equal", [nzr, Ws], (30,), BOOL)], (30,),
           to=TP.FLOAT)
fullcf = n("Cast", [n("Equal", [nzc, Hs], (30,), BOOL)], (30,),
           to=TP.FLOAT)
rT = n("ArgMax", [fullrf], (1,), I64, axis=0, keepdims=1)
rB = n("ArgMax", [fullrf], (1,), I64, axis=0, keepdims=1,
       select_last_index=1)
cL = n("ArgMax", [fullcf], (1,), I64, axis=0, keepdims=1)
cR = n("ArgMax", [fullcf], (1,), I64, axis=0, keepdims=1,
       select_last_index=1)
rTf = n("Cast", [rT], (1,), to=TP.FLOAT)
rBf = n("Cast", [rB], (1,), to=TP.FLOAT)
cLf = n("Cast", [cL], (1,), to=TP.FLOAT)
cRf = n("Cast", [cR], (1,), to=TP.FLOAT)

# line colors: T/B at (rT/rB, cL+1); L/R at (rT+1, cL/cR)
cL1i = n("Cast", [n("Add", [cLf, c1f], (1,))], (1,), I32, to=I32)
rT1i = n("Cast", [n("Add", [rTf, c1f], (1,))], (1,), I32, to=I32)
rTi = n("Cast", [rTf], (1,), I32, to=I32)
rBi = n("Cast", [rBf], (1,), I32, to=I32)
cLi = n("Cast", [cLf], (1,), I32, to=I32)
cRi = n("Cast", [cRf], (1,), I32, to=I32)
gT = n("Gather", [VPh, rTi], (1, 26), F16, axis=0)
gB = n("Gather", [VPh, rBi], (1, 26), F16, axis=0)
gM = n("Gather", [VPh, rT1i], (1, 26), F16, axis=0)
Tc = n("Gather", [gT, cL1i], (1, 1), F16, axis=1)
Bc = n("Gather", [gB, cL1i], (1, 1), F16, axis=1)
Lc = n("Gather", [gM, cLi], (1, 1), F16, axis=1)
Rc = n("Gather", [gM, cRi], (1, 1), F16, axis=1)

# strict-interior 1-D masks
colm = n("And", [n("Greater", [i23r, cLf], (1, 26), BOOL),
                 n("Less", [i23r, cRf], (1, 26), BOOL)], (1, 26), BOOL)
rowm = n("And", [n("Greater", [i23c, rTf], (26, 1), BOOL),
                 n("Less", [i23c, rBf], (26, 1), BOOL)], (26, 1), BOOL)


def ray(color, dirmask, pos, axes, mshape):
    Mb = n("Equal", [VPh, color], (26, 26), BOOL)
    pm = n("Where", [dirmask, pos, mneg], pos_shape(pos), F16)
    Wsel = n("Where", [Mb, pm, mneg], (26, 26), F16)
    rmax = n("ReduceMax", [Wsel], mshape, F16, axes=axes, keepdims=1)
    return n("LessOrEqual", [pos, rmax], (26, 26), BOOL)


def pos_shape(pos):
    return (1, 26) if pos in (iR16, nR16) else (26, 1)


rayL = ray(Lc, colm, iR16, [1], (26, 1))
rayR = ray(Rc, colm, nR16, [1], (26, 1))
rayT = ray(Tc, rowm, iC16, [0], (1, 26))
rayB = ray(Bc, rowm, nC16, [0], (1, 26))

W4 = n("Where", [rayB, Bc, zeroh], (26, 26), F16)
W3 = n("Where", [rayT, Tc, W4], (26, 26), F16)
W2 = n("Where", [rayR, Rc, W3], (26, 26), F16)
W1 = n("Where", [rayL, Lc, W2], (26, 26), F16)

rin = n("And", [n("GreaterOrEqual", [i23c, rTf], (26, 1), BOOL),
                n("LessOrEqual", [i23c, rBf], (26, 1), BOOL)],
        (26, 1), BOOL)
cin = n("And", [n("GreaterOrEqual", [i23r, cLf], (1, 26), BOOL),
                n("LessOrEqual", [i23r, cRf], (1, 26), BOOL)],
        (1, 26), BOOL)
inrect = n("And", [rin, cin], (26, 26), BOOL)
interior = n("And", [rowm, colm], (26, 26), BOOL)
border = n("And", [inrect, n("Not", [interior], (26, 26), BOOL)],
           (26, 26), BOOL)
VN0 = n("Where", [border, VPh, W1], (26, 26), F16)
VN1 = n("Where", [inrect, VN0, nanh], (26, 26), F16)

# shift rect to origin: 1-px NaN pad + clamped index Gathers
VN1p = n("Pad", [VN1, pads11, nanh], (27, 27), F16)
ri = n("Cast", [n("Min", [n("Add", [iota30, rTf], (30,)), c26f], (30,))],
       (30,), I32, to=I32)
ci = n("Cast", [n("Min", [n("Add", [iota30, cLf], (30,)), c26f], (30,))],
       (30,), I32, to=I32)
G = n("Gather", [VN1p, ri], (30, 27), F16, axis=0)
G2 = n("Gather", [G, ci], (30, 30), F16, axis=1)
n("Equal", [chioh, G2], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task138",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task138_rays.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task138_rays.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task138.json"))
    bad = tot_ = 0
    for s in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(s, [])):
            gg = np.array(ex["input"])
            if max(gg.shape) > 30:
                continue
            tot_ += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (out.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 3:
                    print("MISMATCH", s, kk)
    print(f"exact {tot_-bad}/{tot_}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task138_rays.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

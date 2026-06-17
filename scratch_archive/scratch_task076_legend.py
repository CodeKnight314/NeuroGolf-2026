"""task076: dihedral decoration copying (ref /tmp/ng/solve076.py
266/266). Legend 4-shape carries 1/3 decorations + a 2-anchor; each
bare 4-shape with its own 2-anchor receives the legend decorations
under the dihedral transform mapping legend(shape, anchor) onto
target(shape, anchor). First-matching D in fixed order; paint only
empty cells; stamps never collide (mined).

ONNX: 15x15 frame (grids 13..15). Anchors = TopK(4) on lex-descending
2-cell scores. 11x11 windows (max cheb radius 5 from anchor, mined)
via double-Gather from zero-padded 16x16. Own-comp isolation by 6x
MaxPool3x3-masked flood (8-conn comps => foreign cells cheb>=2, 3x3
cannot leap; max flood depth 5 mined). Legend = the anchor whose own
window has 1/3 cells. Dihedral match: dots = MatMul(L4 flips (8,121),
T4 (121,1)) == |L4| (congruent shapes: dot==n4 <=> exact equality).
First match via ArgMax on match*desc; stamp = MatMul(Dsel, flip
matrix), placed by clamped sentinel double-Gather; Add-combined.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
I64 = TP.INT64
BOOL = TP.BOOL
nodes, inits, vinfo = [], [], []
cnt_ = 0
N = 15
WS = 11
R = 5

DIH = [
    lambda y, x: (y, x), lambda y, x: (y, -x),
    lambda y, x: (-y, x), lambda y, x: (-y, -x),
    lambda y, x: (x, y), lambda y, x: (x, -y),
    lambda y, x: (-x, y), lambda y, x: (-x, -y),
]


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


E15 = ini(np.eye(N, 30, dtype=np.float32))
arange10 = ini(np.arange(10, dtype=np.float32))
ones10 = ini(np.ones(10, dtype=np.float32))
onex = ini([1.0])
zeroh = ini(np.float16(0.0), np.float16)
halfh = ini(np.float16(0.5), np.float16)
c2h = ini(np.float16(2.0), np.float16)
c4h = ini(np.float16(4.0), np.float16)
c1h = ini(np.float16(1.0), np.float16)
c3h = ini(np.float16(3.0), np.float16)
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
desc225 = ini((226 - np.arange(225, dtype=np.float16)), np.float16)
k4 = ini([4], np.int64)
c15i = ini(np.int64(15), np.int64)
iota11 = ini(np.arange(WS, dtype=np.int64), np.int64)
iota15 = ini(np.arange(N, dtype=np.int64), np.int64)
i0 = ini(np.int64(0), np.int64)
i5 = ini(np.int64(5), np.int64)
i10 = ini(np.int64(10), np.int64)
i11 = ini(np.int64(11), np.int64)
i14 = ini(np.int64(14), np.int64)
i15 = ini(np.int64(15), np.int64)
sh225 = ini([225], np.int64)
sh121 = ini([121], np.int64)
sh121x1 = ini([121, 1], np.int64)
sh1x8 = ini([1, 8], np.int64)
shwin = ini([1, 1, WS, WS], np.int64)
desc81 = ini((8 - np.arange(8, dtype=np.float16)).reshape(8, 1),
             np.float16)
iota81 = ini(np.arange(8, dtype=np.int64).reshape(8, 1), np.int64)
seed = np.zeros((1, 1, WS, WS), np.float16)
seed[0, 0, R, R] = 1
seedw = ini(seed, np.float16)
pad1 = ini([0, 0, 0, 0, 0, 0, 1, 1], np.int64)
padw = ini([0, 0, 0, 0, 0, 0, 1, 1], np.int64)
pad30 = ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64)

# dihedral perm tables: out(u) = Lw(Dinv(u))
perms = []
for D in DIH:
    inv = {}
    for py in range(-R, R + 1):
        for px in range(-R, R + 1):
            u = D(py, px)
            inv[u] = (py, px)
    tab = np.zeros(WS * WS, np.int64)
    for ay in range(WS):
        for ax in range(WS):
            py, px = inv[(ay - R, ax - R)]
            tab[ay * WS + ax] = (py + R) * WS + (px + R)
    perms.append(ini(tab.reshape(1, WS * WS), np.int64))


def ext(sel):
    return n("Einsum", [E15, "input", E15, sel, onex], (1, 1, N, N),
             equation="ih,bchw,jw,c,x->bxij")


V = ext(arange10)
Occ = ext(ones10)
Vh = n("Cast", [V], (1, 1, N, N), F16, to=F16)
Occh = n("Cast", [Occ], (1, 1, N, N), F16, to=F16)
Vp = n("Pad", [Vh, pad1], (1, 1, N + 1, N + 1), F16)

# --- anchors ---
ch2b = n("Equal", [Vh, c2h], (1, 1, N, N), BOOL)
ch2h = n("Cast", [ch2b], (1, 1, N, N), F16, to=F16)
flat2 = n("Reshape", [ch2h, sh225], (225,), F16)
scores = n("Mul", [flat2, desc225], (225,), F16)
tkv = "tkvals"; tki = "tkidx"
nodes.append(H.make_node("TopK", [scores, k4], [tkv, tki], axis=0,
                         largest=1, sorted=1))
vinfo.append(H.make_tensor_value_info(tkv, F16, (4,)))
vinfo.append(H.make_tensor_value_info(tki, I64, (4,)))
cnt_ += 1

wins = []
anchors = []
for k in range(4):
    ksel = ini([k], np.int64)
    idx = n("Gather", [tki, ksel], (1,), I64, axis=0)
    val = n("Gather", [tkv, ksel], (1,), F16, axis=0)
    valid = n("Greater", [val, halfh], (1,), BOOL)
    r = n("Div", [idx, c15i], (1,), I64)
    c = n("Mod", [idx, c15i], (1,), I64, fmod=0)
    rm5 = n("Sub", [r, i5], (1,), I64)
    cm5 = n("Sub", [c, i5], (1,), I64)
    u = n("Add", [rm5, iota11], (WS,), I64)
    uin = n("And", [n("GreaterOrEqual", [u, i0], (WS,), BOOL),
                    n("LessOrEqual", [u, i14], (WS,), BOOL)],
            (WS,), BOOL)
    wr = n("Where", [uin, u, i15], (WS,), I64)
    v = n("Add", [cm5, iota11], (WS,), I64)
    vin = n("And", [n("GreaterOrEqual", [v, i0], (WS,), BOOL),
                    n("LessOrEqual", [v, i14], (WS,), BOOL)],
            (WS,), BOOL)
    wc = n("Where", [vin, v, i15], (WS,), I64)
    g1 = n("Gather", [Vp, wr], (1, 1, WS, N + 1), F16, axis=2)
    g2 = n("Gather", [g1, wc], (1, 1, WS, WS), F16, axis=3)
    wins.append(g2)
    anchors.append(dict(valid=valid, rm5=rm5, cm5=cm5))

Wst = n("Concat", wins, (1, 4, WS, WS), F16, axis=1)
nzb = n("Greater", [Wst, halfh], (1, 4, WS, WS), BOOL)
nz16 = n("Cast", [nzb], (1, 4, WS, WS), F16, to=F16)
F0 = n("Mul", [seedw, nz16], (1, 4, WS, WS), F16)
Fc = F0
for _ in range(6):
    d = n("MaxPool", [Fc], (1, 4, WS, WS), F16, kernel_shape=[3, 3],
          pads=[1, 1, 1, 1])
    Fc = n("Mul", [d, nz16], (1, 4, WS, WS), F16)
OV = n("Mul", [Wst, Fc], (1, 4, WS, WS), F16)

# --- legend selection ---
e1 = n("Equal", [OV, c1h], (1, 4, WS, WS), BOOL)
e3 = n("Equal", [OV, c3h], (1, 4, WS, WS), BOOL)
e13 = n("Or", [e1, e3], (1, 4, WS, WS), BOOL)
e13h = n("Cast", [e13], (1, 4, WS, WS), F16, to=F16)
leg16 = n("ReduceMax", [e13h], (1, 4, 1, 1), F16, axes=[2, 3],
          keepdims=1)
vstack = n("Concat", [a["valid"] for a in anchors], (4,), BOOL, axis=0)
v16 = n("Cast", [vstack], (4,), F16, to=F16)
v411 = n("Reshape", [v16, ini([1, 4, 1, 1], np.int64)],
         (1, 4, 1, 1), F16)
legsel = n("Mul", [leg16, v411], (1, 4, 1, 1), F16)
Lsel = n("Mul", [OV, legsel], (1, 4, WS, WS), F16)
Lw = n("ReduceSum", [Lsel, ini([1], np.int64)], (1, 1, WS, WS), F16,
       keepdims=1)
Lflat = n("Reshape", [Lw, sh121], (WS * WS,), F16)
flips = [n("Gather", [Lflat, p], (1, WS * WS), F16, axis=0)
         for p in perms]
Lmat = n("Concat", flips, (8, WS * WS), F16, axis=0)
L4mat = n("Cast", [n("Equal", [Lmat, c4h], (8, WS * WS), BOOL)],
          (8, WS * WS), F16, to=F16)
n4 = n("ReduceSum", [n("Cast", [n("Equal", [Lflat, c4h],
                                 (WS * WS,), BOOL)],
                       (WS * WS,), F16, to=F16)], (), F16, keepdims=0,
       noop_with_empty_axes=0)

# --- per-anchor target processing ---
planes = []
for k in range(4):
    a = anchors[k]
    ksel = ini([k], np.int64)
    OVk = n("Gather", [OV, ksel], (1, 1, WS, WS), F16, axis=1)
    T4 = n("Cast", [n("Equal", [OVk, c4h], (1, 1, WS, WS), BOOL)],
           (1, 1, WS, WS), F16, to=F16)
    T4f = n("Reshape", [T4, sh121x1], (WS * WS, 1), F16)
    dots = n("MatMul", [L4mat, T4f], (8, 1), F16)
    mb = n("Equal", [dots, n4], (8, 1), BOOL)
    m16 = n("Cast", [mb], (8, 1), F16, to=F16)
    scored = n("Mul", [m16, desc81], (8, 1), F16)
    am = n("ArgMax", [scored], (1, 1), I64, axis=0, keepdims=1)
    dselb = n("Equal", [iota81, am], (8, 1), BOOL)
    dsel = n("Cast", [dselb], (8, 1), F16, to=F16)
    dsel8 = n("Reshape", [dsel, sh1x8], (1, 8), F16)
    stamp = n("MatMul", [dsel8, Lmat], (1, WS * WS), F16)
    anyh = n("ReduceMax", [m16], (), F16, keepdims=0)
    legk = n("Gather", [n("Reshape", [leg16, ini([4], np.int64)],
                          (4,), F16), ksel], (1,), F16, axis=0)
    vk = n("Gather", [v16, ksel], (1,), F16, axis=0)
    notleg = n("Sub", [n("Cast", [n("Greater", [vk, halfh], (1,),
                                   BOOL)], (1,), F16, to=F16),
                       legk], (1,), F16)
    gate = n("Mul", [n("Mul", [anyh, vk], (1,), F16), notleg],
             (1,), F16)
    sg = n("Mul", [stamp, gate], (1, WS * WS), F16)
    sw = n("Reshape", [sg, shwin], (1, 1, WS, WS), F16)
    swp = n("Pad", [sw, padw], (1, 1, WS + 1, WS + 1), F16)
    pu = n("Sub", [iota15, a["rm5"]], (N,), I64)
    pin = n("And", [n("GreaterOrEqual", [pu, i0], (N,), BOOL),
                    n("LessOrEqual", [pu, i10], (N,), BOOL)],
            (N,), BOOL)
    pr = n("Where", [pin, pu, i11], (N,), I64)
    pv = n("Sub", [iota15, a["cm5"]], (N,), I64)
    pvin = n("And", [n("GreaterOrEqual", [pv, i0], (N,), BOOL),
                     n("LessOrEqual", [pv, i10], (N,), BOOL)],
             (N,), BOOL)
    pc = n("Where", [pvin, pv, i11], (N,), I64)
    h1 = n("Gather", [swp, pr], (1, 1, N, WS + 1), F16, axis=2)
    h2 = n("Gather", [h1, pc], (1, 1, N, N), F16, axis=3)
    planes.append(h2)

S0 = n("Add", [planes[0], planes[1]], (1, 1, N, N), F16)
S1 = n("Add", [S0, planes[2]], (1, 1, N, N), F16)
S = n("Add", [S1, planes[3]], (1, 1, N, N), F16)
emp = n("Cast", [n("Equal", [Vh, zeroh], (1, 1, N, N), BOOL)],
        (1, 1, N, N), F16, to=F16)
paint = n("Mul", [S, emp], (1, 1, N, N), F16)
V1 = n("Add", [Vh, Occh], (1, 1, N, N), F16)
V2 = n("Add", [V1, paint], (1, 1, N, N), F16)
V30 = n("Pad", [V2, pad30], (1, 1, 30, 30), F16)
n("Equal", [V30, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task076",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task076_legend.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task076_legend.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task076.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task076_legend.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()

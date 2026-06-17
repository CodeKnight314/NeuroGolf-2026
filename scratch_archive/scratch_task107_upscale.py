"""task107: 5x5 input -> k*5 x k*5 output, k = #distinct frame colors + 1
(frame = row4+col4; k in 2..6). Output = nearest-neighbor kx upscale plus
diagonal 2-rays from the 4 corners of the scaled 2x2 block, extending through
zeros until first nonzero or the 5k edge. Verified 266/266 numpy.

Dynamic-k upscale: idx = min(floor(iota/k),4) once, two Gathers (rows, cols)
on the 5x5 value plane -> G2 (1,1,30,30) f16. Rays: TL/BR share diagonal
r-c=D, TR/BL share anti-diagonal r+c=A; extract each diagonal as a (30,)
vector via GatherElements(G2, clamp(i-D)), zero-run visibility via f32
CumSum (S-window == 0), bounds masks; paint back via broadcast
Equal(ciota, cmraw) AND rowflag. V = G2 + 2*ray + 100*(beyond 5k); Equal
palette bool output. No Pad needed (already 30x30).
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


ax123 = ini([1, 2, 3], np.int64)
ax1 = ini([1], np.int64)
ax2 = ini([2], np.int64)
nz10 = ini(np.array([0.0] + [1.0] * 9, np.float32).reshape(1, 10, 1, 1))
vals9 = ini(np.arange(1, 10, dtype=np.float32).reshape(1, 9, 1, 1))
chalf = ini([0.5], np.float32)
onef = ini([1.0], np.float32)
zf = ini([0.0], np.float32)
i30c = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 30, 1), np.float16)
ci30 = ini(np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30), np.float16)
oneh = ini([1.0], np.float16); twoh = ini([2.0], np.float16)
k4h = ini([4.0], np.float16); c5h = ini([5.0], np.float16)
c29h = ini([29.0], np.float16); zeroh = ini([0.0], np.float16)
c100h = ini([100.0], np.float16)
chalfh = ini([0.5], np.float16)
sh30 = ini([30], np.int64)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

# ---- k = #frame colors + 1
row4 = n("Slice", ["input", ini([0, 4, 0], np.int64), ini([10, 5, 5], np.int64), ax123], (1, 10, 1, 5))
col4 = n("Slice", ["input", ini([0, 0, 4], np.int64), ini([10, 5, 5], np.int64), ax123], (1, 10, 5, 1))
m1 = n("ReduceMax", [row4], (1, 10, 1, 1), axes=[3], keepdims=1)
m2 = n("ReduceMax", [col4], (1, 10, 1, 1), axes=[2], keepdims=1)
fr = n("Max", [m1, m2], (1, 10, 1, 1))
frm = n("Mul", [fr, nz10], (1, 10, 1, 1))
gb = n("Greater", [frm, chalf], (1, 10, 1, 1), BOOL)
gf = n("Cast", [gb], (1, 10, 1, 1), to=F32)
kc = n("ReduceSum", [gf, ax1], (1, 1, 1, 1), keepdims=1)
kf = n("Add", [kc, onef], (1, 1, 1, 1))
kh = n("Cast", [kf], (1, 1, 1, 1), F16, to=F16)

# ---- block top-left (br, bc) in inner 4x4
in44 = n("Slice", ["input", ini([1, 0, 0], np.int64), ini([10, 4, 4], np.int64), ax123], (1, 9, 4, 4))
rp = n("ReduceMax", [in44], (1, 1, 4, 1), axes=[1, 3], keepdims=1)
cp = n("ReduceMax", [in44], (1, 1, 1, 4), axes=[1, 2], keepdims=1)
br = n("ArgMax", [rp], (1, 1, 1, 1), I64, axis=2, keepdims=1)
bc = n("ArgMax", [cp], (1, 1, 1, 1), I64, axis=3, keepdims=1)
brh = n("Cast", [br], (1, 1, 1, 1), F16, to=F16)
bch = n("Cast", [bc], (1, 1, 1, 1), F16, to=F16)

# ---- 5x5 value plane
in55 = n("Slice", ["input", ini([1, 0, 0], np.int64), ini([10, 5, 5], np.int64), ax123], (1, 9, 5, 5))
V5 = n("Conv", [in55, vals9], (1, 1, 5, 5))
V5h = n("Cast", [V5], (1, 1, 5, 5), F16, to=F16)

# ---- upscale indices and G2
dv = n("Div", [i30c, kh], (1, 1, 30, 1), F16)
fl = n("Floor", [dv], (1, 1, 30, 1), F16)
mn = n("Min", [fl, k4h], (1, 1, 30, 1), F16)
ri4 = n("Cast", [mn], (1, 1, 30, 1), I64, to=I64)
ridx = n("Reshape", [ri4, sh30], (30,), I64)
G1 = n("Gather", [V5h, ridx], (1, 1, 30, 5), F16, axis=2)
G2 = n("Gather", [G1, ridx], (1, 1, 30, 30), F16, axis=3)

# ---- scaled block corner scalars
brk = n("Mul", [brh, kh], (1, 1, 1, 1), F16)
bck = n("Mul", [bch, kh], (1, 1, 1, 1), F16)
br2 = n("Add", [brh, twoh], (1, 1, 1, 1), F16)
bc2 = n("Add", [bch, twoh], (1, 1, 1, 1), F16)
r1 = n("Sub", [n("Mul", [br2, kh], (1, 1, 1, 1), F16), oneh], (1, 1, 1, 1), F16)
c1 = n("Sub", [n("Mul", [bc2, kh], (1, 1, 1, 1), F16), oneh], (1, 1, 1, 1), F16)
D = n("Sub", [brk, bck], (1, 1, 1, 1), F16)
A = n("Add", [brk, c1], (1, 1, 1, 1), F16)
fk5 = n("Mul", [kh, c5h], (1, 1, 1, 1), F16)
brkm1 = n("Sub", [brk, oneh], (1, 1, 1, 1), F16)
sh1 = ini([1], np.int64)
bm1i = n("Reshape", [n("Cast", [brkm1], (1, 1, 1, 1), I64, to=I64), sh1], (1,), I64)
r1i = n("Reshape", [n("Cast", [r1], (1, 1, 1, 1), I64, to=I64), sh1], (1,), I64)


def diag_flagplane(cmraw):
    """cmraw (1,1,30,1) f16 = target col per row; returns bool ray plane."""
    cmcl = n("Clip", [cmraw, zeroh, c29h], (1, 1, 30, 1), F16)
    cmi = n("Cast", [cmcl], (1, 1, 30, 1), I64, to=I64)
    v = n("GatherElements", [G2, cmi], (1, 1, 30, 1), F16, axis=3)
    nzb = n("Greater", [v, chalfh], (1, 1, 30, 1), BOOL)
    nzf = n("Cast", [nzb], (1, 1, 30, 1), to=F32)
    S = n("CumSum", [nzf, ax2], (1, 1, 30, 1))
    Sx = n("Sub", [S, nzf], (1, 1, 30, 1))
    Sb = n("Gather", [S, bm1i], (1, 1, 1, 1), axis=2)
    d1 = n("Sub", [Sb, Sx], (1, 1, 30, 1))
    e1 = n("Equal", [d1, zf], (1, 1, 30, 1), BOOL)
    lt = n("Less", [i30c, brk], (1, 1, 30, 1), BOOL)
    TL = n("And", [lt, e1], (1, 1, 30, 1), BOOL)
    Sr1 = n("Gather", [S, r1i], (1, 1, 1, 1), axis=2)
    d2 = n("Sub", [S, Sr1], (1, 1, 30, 1))
    e2 = n("Equal", [d2, zf], (1, 1, 30, 1), BOOL)
    gt = n("Greater", [i30c, r1], (1, 1, 30, 1), BOOL)
    BR = n("And", [gt, e2], (1, 1, 30, 1), BOOL)
    b1 = n("GreaterOrEqual", [cmraw, zeroh], (1, 1, 30, 1), BOOL)
    b2 = n("Less", [cmraw, fk5], (1, 1, 30, 1), BOOL)
    b3 = n("Less", [i30c, fk5], (1, 1, 30, 1), BOOL)
    bnd = n("And", [n("And", [b1, b2], (1, 1, 30, 1), BOOL), b3], (1, 1, 30, 1), BOOL)
    flag = n("And", [n("Or", [TL, BR], (1, 1, 30, 1), BOOL), bnd], (1, 1, 30, 1), BOOL)
    colm = n("Equal", [ci30, cmraw], (1, 1, 30, 30), BOOL)
    return n("And", [colm, flag], (1, 1, 30, 30), BOOL)


cm_main = n("Sub", [i30c, D], (1, 1, 30, 1), F16)
cm_anti = n("Sub", [A, i30c], (1, 1, 30, 1), F16)
Pm = diag_flagplane(cm_main)
Pa = diag_flagplane(cm_anti)
ray = n("Or", [Pm, Pa], (1, 1, 30, 30), BOOL)
rayf = n("Cast", [ray], (1, 1, 30, 30), F16, to=F16)
ray2 = n("Mul", [rayf, twoh], (1, 1, 30, 30), F16)

rgeb = n("GreaterOrEqual", [i30c, fk5], (1, 1, 30, 1), BOOL)
rgef = n("Cast", [rgeb], (1, 1, 30, 1), F16, to=F16)
rge = n("Mul", [rgef, c100h], (1, 1, 30, 1), F16)
cgeb = n("GreaterOrEqual", [ci30, fk5], (1, 1, 1, 30), BOOL)
cgef = n("Cast", [cgeb], (1, 1, 1, 30), F16, to=F16)
cge = n("Mul", [cgef, c100h], (1, 1, 1, 30), F16)
off = n("Add", [rge, cge], (1, 1, 30, 30), F16)
V0 = n("Add", [G2, ray2], (1, 1, 30, 30), F16)
V = n("Add", [V0, off], (1, 1, 30, 30), F16)
n("Equal", [V, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task107",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task107_upscale.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task107_upscale.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task107.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task107_upscale.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

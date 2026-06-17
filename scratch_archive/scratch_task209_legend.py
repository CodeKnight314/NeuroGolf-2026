"""task209: four 4-cells mark a region; a legend pattern outside it gets
scaled xs (s in {2,3,4}) and painted into the region, anchored so the
partially-rendered blocks align; output = cropped region (corners kept 4).
Closed-form match via 4 probes (verified 266/266 numpy): P1 lex-min(r,c),
P2 lex-min(c,r), P3 lex-max(r,c), P4 lex-max(c,r) of in-region nonzero;
P1 maps to legend cell (li,lj) of its color; P2/P3/P4 give relative
constraints (sub-offsets (0,0),(s-1,s-1),(s-1,s-1)); per s: divisibility
+ shifted-legend equality masks -> candidate (li,lj) lex-first; first
valid s wins. Paint = floor-div double Gather of the legend window.

ONNX: 20x20 crop (all grids <= 20x20; legends <= 3x5 -> 6x6 window;
exactly four 4s; legend never contains 4). Scalar math f32 (f16 1/3 is
inexact). Cost ~? = see scorer.
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F32 = TP.FLOAT
F16 = TP.FLOAT16
I64 = TP.INT64
BOOL = TP.BOOL
nodes, inits, vinfo = [], [], []
cnt = 0
N = 20
L = 6   # legend window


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


E20 = ini(np.eye(N, 30, dtype=np.float32))
chio = ini(np.arange(10, dtype=np.float32))
onex = ini([1.0])
half = ini([0.5], np.float16)
fourf = ini([4.0], np.float16)
big = ini([10000.0], np.float16)
neg1 = ini([-1.0], np.float16)
c32 = ini([32.0], np.float16)
c8 = ini([8.0], np.float16)
onef = ini([1.0], np.float16)
zf = ini([0.0], np.float16)
i20 = ini(np.arange(N, dtype=np.float16), np.float16)
i6 = ini(np.arange(L, dtype=np.float16), np.float16)
rowp = ini(np.arange(N, dtype=np.float16).reshape(1, 1, N, 1), np.float16)
colp = ini(np.arange(N, dtype=np.float16).reshape(1, 1, 1, N), np.float16)
sc6 = ini((np.arange(L).reshape(L, 1) * 8.0 + np.arange(L))
          .reshape(1, 1, L, L), np.float16)
s1p = ini((np.arange(N).reshape(N, 1) * 32.0 + np.arange(N))
          .reshape(1, 1, N, N), np.float16)
s2p = ini((np.arange(N).reshape(1, N) * 32.0
           + np.arange(N).reshape(N, 1)).reshape(1, 1, N, N), np.float16)
sh1 = ini([1], np.int64)
padHW1 = ini([0, 0, 0, 0, 0, 0, 1, 1], np.int64)
padout = ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64)
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
fourh = ini([4.0], np.float16)
oneh = ini([1.0], np.float16)

V32 = n("Einsum", [E20, "input", E20, chio, onex], (1, 1, N, N),
        equation="ih,bchw,jw,c,x->bxij")
V = n("Cast", [V32], (1, 1, N, N), F16, to=F16)
nz = n("Greater", [V, half], (1, 1, N, N), BOOL)
m4 = n("Equal", [V, fourf], (1, 1, N, N), BOOL)


def amin(mask, score):
    w = n("Where", [mask, score, big], (1, 1, N, N), F16)
    return n("ReduceMin", [w], (1, 1, 1, 1), F16, axes=[2, 3], keepdims=1)


def amax(mask, score):
    w = n("Where", [mask, score, neg1], (1, 1, N, N), F16)
    return n("ReduceMax", [w], (1, 1, 1, 1), F16, axes=[2, 3], keepdims=1)


# region bbox from the four 4s
r0 = amin(m4, rowp); r1 = amax(m4, rowp)
c0 = amin(m4, colp); c1 = amax(m4, colp)

rin = n("And", [n("GreaterOrEqual", [rowp, r0], (1, 1, N, 1), BOOL),
                n("LessOrEqual", [rowp, r1], (1, 1, N, 1), BOOL)],
        (1, 1, N, 1), BOOL)
cin = n("And", [n("GreaterOrEqual", [colp, c0], (1, 1, 1, N), BOOL),
                n("LessOrEqual", [colp, c1], (1, 1, 1, N), BOOL)],
        (1, 1, 1, N), BOOL)
inR = n("And", [rin, cin], (1, 1, N, N), BOOL)
ninR = n("Not", [inR], (1, 1, N, N), BOOL)
nzin = n("And", [n("And", [nz, inR], (1, 1, N, N), BOOL),
                 n("Not", [m4], (1, 1, N, N), BOOL)], (1, 1, N, N), BOOL)
nzout = n("And", [nz, ninR], (1, 1, N, N), BOOL)

# legend bbox + 6x6 value window
lr0 = amin(nzout, rowp); lr1 = amax(nzout, rowp)
lc0 = amin(nzout, colp); lc1 = amax(nzout, colp)
ninf = n("Cast", [ninR], (1, 1, N, N), F16, to=F16)
Vout = n("Mul", [V, ninf], (1, 1, N, N), F16)
Vop = n("Pad", [Vout, padHW1], (1, 1, N + 1, N + 1), F16)


def sc1(x):
    return n("Reshape", [x, sh1], (1,), F16)


def idxv(iota, off, sentf, m):
    a = n("Add", [iota, sc1(off)], (m,), F16)
    lt = n("Less", [a, zf], (m,), BOOL)
    w = n("Where", [lt, sentf, a], (m,), F16)
    mn = n("Min", [w, sentf], (m,), F16)
    return n("Cast", [mn], (m,), I64, to=I64)


sentN = ini([float(N)], np.float16)
sent6 = ini([float(L)], np.float16)
ir = idxv(i6, lr0, sentN, L)
g1 = n("Gather", [Vop, ir], (1, 1, L, N + 1), F16, axis=2)
ic = idxv(i6, lc0, sentN, L)
Leg0 = n("Gather", [g1, ic], (1, 1, L, L), F16, axis=3)
# mask beyond legend dims
LHm1 = n("Sub", [lr1, lr0], (1, 1, 1, 1), F16)
LWm1 = n("Sub", [lc1, lc0], (1, 1, 1, 1), F16)
i6r = ini(np.arange(L, dtype=np.float16).reshape(1, 1, L, 1), np.float16)
i6c = ini(np.arange(L, dtype=np.float16).reshape(1, 1, 1, L), np.float16)
mr = n("LessOrEqual", [i6r, LHm1], (1, 1, L, 1), BOOL)
mc = n("LessOrEqual", [i6c, LWm1], (1, 1, 1, L), BOOL)
mrc = n("And", [mr, mc], (1, 1, L, L), BOOL)
mf = n("Cast", [mrc], (1, 1, L, L), F16, to=F16)
Leg = n("Mul", [Leg0, mf], (1, 1, L, L), F16)
Legp = n("Pad", [Leg, padHW1], (1, 1, L + 1, L + 1), F16)

def split(s, base):
    a = n("Floor", [n("Div", [s, base], (1, 1, 1, 1), F16)], (1, 1, 1, 1),
          F16)
    b = n("Sub", [s, n("Mul", [a, base], (1, 1, 1, 1), F16)], (1, 1, 1, 1),
          F16)
    return a, b


v1 = amin(nzin, s1p); P1r, P1c = split(v1, c32)
v2 = amin(nzin, s2p); P2c, P2r = split(v2, c32)
v3 = amax(nzin, s1p); P3r, P3c = split(v3, c32)
v4 = amax(nzin, s2p); P4c, P4r = split(v4, c32)


def cell(plane, rf, cf, w):  # value at dynamic (rf,cf) from (1,1,w+1,w+1) pad
    ri = n("Cast", [sc1(rf)], (1,), I64, to=I64)
    ci = n("Cast", [sc1(cf)], (1,), I64, to=I64)
    g = n("Gather", [plane, ri], (1, 1, 1, w + 1), F16, axis=2)
    return n("Gather", [g, ci], (1, 1, 1, 1), F16, axis=3)


Vfp = n("Pad", [V, padHW1], (1, 1, N + 1, N + 1), F16)
C1 = cell(Vfp, P1r, P1c, N)
C2 = cell(Vfp, P2r, P2c, N)
C3 = cell(Vfp, P3r, P3c, N)
C4 = cell(Vfp, P4r, P4c, N)

# per-s branch
branches = []
for s in (2, 3, 4):
    sf = ini([float(s)], np.float16)
    sm1 = ini([float(s - 1)], np.float16)
    subs = [(P2r, P2c, zf, C2), (P3r, P3c, sm1, C3), (P4r, P4c, sm1, C4)]
    cand = n("Equal", [Leg, C1], (1, 1, L, L), BOOL)
    valid = None
    for (pr, pc, sub, Ck) in subs:
        dr = n("Sub", [n("Sub", [pr, P1r], (1, 1, 1, 1), F16), sub],
               (1, 1, 1, 1), F16)
        dc = n("Sub", [n("Sub", [pc, P1c], (1, 1, 1, 1), F16), sub],
               (1, 1, 1, 1), F16)
        er = n("Div", [dr, sf], (1, 1, 1, 1), F16)
        ec = n("Div", [dc, sf], (1, 1, 1, 1), F16)
        okr = n("Equal", [n("Floor", [er], (1, 1, 1, 1), F16), er],
                (1, 1, 1, 1), BOOL)
        okc = n("Equal", [n("Floor", [ec], (1, 1, 1, 1), F16), ec],
                (1, 1, 1, 1), BOOL)
        dv = n("And", [okr, okc], (1, 1, 1, 1), BOOL)
        valid = dv if valid is None else n("And", [valid, dv],
                                           (1, 1, 1, 1), BOOL)
        # shifted legend == Ck
        sir = idxv(i6, er, sent6, L)
        sg = n("Gather", [Legp, sir], (1, 1, L, L + 1), F16, axis=2)
        sic = idxv(i6, ec, sent6, L)
        sh = n("Gather", [sg, sic], (1, 1, L, L), F16, axis=3)
        eq = n("Equal", [sh, Ck], (1, 1, L, L), BOOL)
        cand = n("And", [cand, eq], (1, 1, L, L), BOOL)
    anyc = n("ReduceMax", [n("Cast", [cand], (1, 1, L, L), F16, to=F16)],
             (1, 1, 1, 1), F16, axes=[2, 3], keepdims=1)
    anyb = n("Greater", [anyc, half], (1, 1, 1, 1), BOOL)
    vall = n("And", [valid, anyb], (1, 1, 1, 1), BOOL)
    wsc = n("Where", [cand, sc6, big], (1, 1, L, L), F16)
    lv = n("ReduceMin", [wsc], (1, 1, 1, 1), F16, axes=[2, 3], keepdims=1)
    li, lj = split(lv, c8)
    ar = n("Sub", [P1r, n("Mul", [li, sf], (1, 1, 1, 1), F16)],
           (1, 1, 1, 1), F16)
    ac = n("Sub", [P1c, n("Mul", [lj, sf], (1, 1, 1, 1), F16)],
           (1, 1, 1, 1), F16)
    branches.append((vall, sf, ar, ac))

# select first valid branch
def sel(cond, a, b):
    return n("Where", [cond, a, b], (1, 1, 1, 1), F16)


v2b, s2v, ar2, ac2 = branches[0]
v3b, s3v, ar3, ac3 = branches[1]
v4b, s4v, ar4, ac4 = branches[2]
sS = sel(v2b, ini([2.0], np.float16),
         sel(v3b, ini([3.0], np.float16), ini([4.0], np.float16)))
arS = sel(v2b, ar2, sel(v3b, ar3, ar4))
acS = sel(v2b, ac2, sel(v3b, ac3, ac4))

# paint: out frame y -> legend idx floor((y + r0 - ar)/s)
offr = n("Sub", [r0, arS], (1, 1, 1, 1), F16)
offc = n("Sub", [c0, acS], (1, 1, 1, 1), F16)
pr = n("Add", [i20, sc1(offr)], (N,), F16)
pc = n("Add", [i20, sc1(offc)], (N,), F16)


def paintidx(p):
    d = n("Div", [p, sc1(sS)], (N,), F16)
    f = n("Floor", [d], (N,), F16)
    lt = n("Less", [f, zf], (N,), BOOL)
    w = n("Where", [lt, sent6, f], (N,), F16)
    mn = n("Min", [w, sent6], (N,), F16)
    return n("Cast", [mn], (N,), I64, to=I64)


pir = paintidx(pr)
pg = n("Gather", [Legp, pir], (1, 1, N, L + 1), F16, axis=2)
pic = paintidx(pc)
paintV = n("Gather", [pg, pic], (1, 1, N, N), F16, axis=3)

# corners + extent in output frame
Hm1 = n("Sub", [r1, r0], (1, 1, 1, 1), F16)
Wm1 = n("Sub", [c1, c0], (1, 1, 1, 1), F16)
rsel = n("Or", [n("Equal", [rowp, zf], (1, 1, N, 1), BOOL),
                n("Equal", [rowp, Hm1], (1, 1, N, 1), BOOL)],
         (1, 1, N, 1), BOOL)
csel = n("Or", [n("Equal", [colp, zf], (1, 1, 1, N), BOOL),
                n("Equal", [colp, Wm1], (1, 1, 1, N), BOOL)],
         (1, 1, 1, N), BOOL)
corner = n("And", [rsel, csel], (1, 1, N, N), BOOL)
ext = n("And", [n("LessOrEqual", [rowp, Hm1], (1, 1, N, 1), BOOL),
                n("LessOrEqual", [colp, Wm1], (1, 1, 1, N), BOOL)],
        (1, 1, N, N), BOOL)

Vc = n("Where", [corner, fourh, paintV], (1, 1, N, N), F16)
Vp1 = n("Add", [Vc, oneh], (1, 1, N, N), F16)
extf = n("Cast", [ext], (1, 1, N, N), F16, to=F16)
Vfin = n("Mul", [Vp1, extf], (1, 1, N, N), F16)
Vpad = n("Pad", [Vfin, padout], (1, 1, 30, 30), F16)
n("Equal", [Vpad, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task209",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task209_legend.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task209_legend.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task209.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task209_legend.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()

"""task018: rigid dihedral re-pose. Each shape (wireframe, body color +
exactly 3 embedded marker cells) moves rigidly (one of 8 dihedral D +
translation) so its markers land on the matching-color scattered single
cells; original erased. Placement unique (verified). 266/266 numpy.

ONNX mechanics (verified 266/266 in /tmp/ng/onnxsim018c.py):
- 24x24 canvas. seeds = nz & deg>=3 (one Conv; constellations <=3 cells
  can never have deg 3; every shape has one). Two slots, lex-min seed,
  second excludes first flood.
- 11x11 window at seed (radius<=5 mined), flood = 5x [MaxPool5x5 * nz]
  (jump-2 safe: foreign objects >= cheb 3 away).
- body color = window histogram argmax (counts: body>=2 > markers=1);
  3 marker peels (16i+j score); window nz bbox.
- candidates = cells of marker0 color outside both floods (<=2 mined):
  lex-min/max. Validity per (D x cand): markers 1,2 read from
  VF = V + 100*flood (one read checks color AND non-shape), bbox
  corners inside grid (occupancy H/W). First valid in (D-major,
  cand-minor) order via nested scalar Wheres.
- redraw: 8 static window variants (3 rev-Gathers + 4 Transposes),
  flag-selected; stamp = double Gather at base = t0 - D(rel0); merge
  Max; base canvas = zeros (every single gets covered).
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
N = 24
K = 11
R = 5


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


E24 = ini(np.eye(N, 30, dtype=np.float32))
chio = ini(np.arange(10, dtype=np.float32))
all10 = ini(np.ones(10, dtype=np.float32))
nzsel = ini(np.array([0]+[1]*9, dtype=np.float32))
onex = ini([1.0])
halfh = ini([0.5], np.float16)
bigh = ini([10000.0], np.float16)
neg1h = ini([-1.0], np.float16)
zh = ini([0.0], np.float16)
oneh = ini([1.0], np.float16)
c16h = ini([16.0], np.float16)
c32h = ini([32.0], np.float16)
c100h = ini([100.0], np.float16)
c25 = ini([2.5])
rowp = ini(np.arange(N, dtype=np.float16).reshape(1, 1, N, 1), np.float16)
colp = ini(np.arange(N, dtype=np.float16).reshape(1, 1, 1, N), np.float16)
sc24 = ini((np.arange(N).reshape(N, 1) * 32.0 + np.arange(N))
           .reshape(1, 1, N, N), np.float16)
sc11 = ini((np.arange(K).reshape(K, 1) * 16.0 + np.arange(K))
           .reshape(1, 1, K, K), np.float16)
i11r = ini(np.arange(K, dtype=np.float16).reshape(1, 1, K, 1), np.float16)
i11c = ini(np.arange(K, dtype=np.float16).reshape(1, 1, 1, K), np.float16)
i11 = ini(np.arange(K, dtype=np.float16), np.float16)
i24 = ini(np.arange(N, dtype=np.float16), np.float16)
i9 = ini(np.arange(1, 10, dtype=np.float16).reshape(1, 9, 1, 1), np.float16)
pal9 = ini(np.arange(1, 10, dtype=np.float16).reshape(9, 1, 1), np.float16)
rev11 = ini(np.arange(K - 1, -1, -1), np.int64)
ax23 = ini([2, 3], np.int64)
sh1 = ini([1], np.int64)
padHW1 = ini([0, 0, 0, 0, 0, 0, 1, 1], np.int64)
padout = ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], np.int64)
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)
sentN = ini([float(N)], np.float16)
sentK = ini([float(K)], np.float16)
W3 = np.ones((1, 1, 3, 3), np.float32); W3[0, 0, 1, 1] = 0
w3 = ini(W3)

V32 = n("Einsum", [E24, "input", E24, chio, onex], (1, 1, N, N),
        equation="ih,bchw,jw,c,x->bxij")
Occ32 = n("Einsum", [E24, "input", E24, all10, onex], (1, 1, N, N),
          equation="ih,bchw,jw,c,x->bxij")
V = n("Cast", [V32], (1, 1, N, N), F16, to=F16)
occb = n("Greater", [n("Cast", [Occ32], (1, 1, N, N), F16, to=F16), halfh],
         (1, 1, N, N), BOOL)
nz = n("Greater", [V, halfh], (1, 1, N, N), BOOL)
Vp = n("Pad", [V, padHW1], (1, 1, N + 1, N + 1), F16)

NZ32 = n("Cast", [nz], (1, 1, N, N), F32, to=F32)
deg = n("Conv", [NZ32, w3], (1, 1, N, N), pads=[1, 1, 1, 1])
seedall = n("And", [nz, n("Greater", [deg, c25], (1, 1, N, N), BOOL)],
            (1, 1, N, N), BOOL)

occh0 = n("Cast", [occb], (1, 1, N, N), F16, to=F16)
rocc = n("ReduceMax", [occh0], (1, 1, N, 1), F16, axes=[3], keepdims=1)
cocc = n("ReduceMax", [occh0], (1, 1, 1, N), F16, axes=[2], keepdims=1)
Hgm1 = n("ReduceMax", [n("Mul", [rocc, rowp], (1, 1, N, 1), F16)],
         (1, 1, 1, 1), F16, axes=[2, 3], keepdims=1)
Wgm1 = n("ReduceMax", [n("Mul", [cocc, colp], (1, 1, 1, N), F16)],
         (1, 1, 1, 1), F16, axes=[2, 3], keepdims=1)


def sc1(x):
    return n("Reshape", [x, sh1], (1,), F16)


def idxv(iota, off, sentf, m):
    a = n("Add", [iota, sc1(off)], (m,), F16)
    lt = n("Less", [a, zh], (m,), BOOL)
    w = n("Where", [lt, sentf, a], (m,), F16)
    mn = n("Min", [w, sentf], (m,), F16)
    return n("Cast", [mn], (m,), I64, to=I64)


def split(s, base):
    a = n("Floor", [n("Div", [s, base], (1, 1, 1, 1), F16)], (1, 1, 1, 1),
          F16)
    b = n("Sub", [s, n("Mul", [a, base], (1, 1, 1, 1), F16)], (1, 1, 1, 1),
          F16)
    return a, b


def amin(mask, score, sz):
    w = n("Where", [mask, score, bigh], sz, F16)
    return n("ReduceMin", [w], (1, 1, 1, 1), F16, axes=[2, 3], keepdims=1)


def amax(mask, score, sz):
    w = n("Where", [mask, score, neg1h], sz, F16)
    return n("ReduceMax", [w], (1, 1, 1, 1), F16, axes=[2, 3], keepdims=1)


def cellr(plane, rf, cf, w, tp=F16):  # read scalar at dynamic (rf,cf)
    sw = ini([float(w - 1)], np.float16)

    def clamp(x):
        x1 = sc1(x)
        lt = n("Less", [x1, zh], (1,), BOOL)
        x2 = n("Where", [lt, sw, x1], (1,), F16)
        return n("Cast", [n("Min", [x2, sw], (1,), F16)], (1,), I64,
                 to=I64)

    g = n("Gather", [plane, clamp(rf)], (1, 1, 1, w), tp, axis=2)
    return n("Gather", [g, clamp(cf)], (1, 1, 1, 1), tp, axis=3)


S = (1, 1, 1, 1)


def sadd(a, b): return n("Add", [a, b], S, F16)
def ssub(a, b): return n("Sub", [a, b], S, F16)
def sneg(a): return n("Sub", [zh, a], S, F16)
def sand(a, b): return n("And", [a, b], S, BOOL)
def swhere(c, a, b): return n("Where", [c, a, b], S, F16)


def getwin(seedr, seedc):
    offr = ssub(seedr, ini([float(R)], np.float16))
    offc = ssub(seedc, ini([float(R)], np.float16))
    ir = idxv(i11, offr, sentN, K)
    g1 = n("Gather", [Vp, ir], (1, 1, K, N + 1), F16, axis=2)
    ic = idxv(i11, offc, sentN, K)
    win = n("Gather", [g1, ic], (1, 1, K, K), F16, axis=3)
    wnz = n("Greater", [win, halfh], (1, 1, K, K), BOOL)
    wnzf = n("Cast", [wnz], (1, 1, K, K), F16, to=F16)
    fl = ini(np.pad(np.ones((1, 1)), ((R, R), (R, R)))
             .reshape(1, 1, K, K), np.float16)
    flc = fl
    for _ in range(4):
        d = n("MaxPool", [flc], (1, 1, K, K), F16, kernel_shape=[5, 5],
              pads=[2, 2, 2, 2])
        flc = n("Mul", [d, wnzf], (1, 1, K, K), F16)
    winf = n("Mul", [win, flc], (1, 1, K, K), F16)
    return winf, flc, offr, offc


def stampback(plane11, offr, offc, tpmask=False):
    # place (1,1,K,K) f16 at canvas offset (offr,offc): out(y,x) =
    # plane(y-offr, x-offc)
    pp = n("Pad", [plane11, padHW1], (1, 1, K + 1, K + 1), F16)
    ir = idxv(i24, sneg(offr), sentK, N)
    g1 = n("Gather", [pp, ir], (1, 1, N, K + 1), F16, axis=2)
    ic = idxv(i24, sneg(offc), sentK, N)
    return n("Gather", [g1, ic], (1, 1, N, N), F16, axis=3)


# ---- seeds, windows, floods ----
s1v = amin(seedall, sc24, (1, 1, N, N))
s1r, s1c = split(s1v, c32h)
win1, fl1, off1r, off1c = getwin(s1r, s1c)
fl1c = stampback(fl1, off1r, off1c)
fl1b = n("Greater", [fl1c, halfh], (1, 1, N, N), BOOL)
seed2m = n("And", [seedall, n("Not", [fl1b], (1, 1, N, N), BOOL)],
           (1, 1, N, N), BOOL)
act2f = n("ReduceMax", [n("Cast", [seed2m], (1, 1, N, N), F16, to=F16)],
          S, F16, axes=[2, 3], keepdims=1)
act2 = n("Greater", [act2f, halfh], S, BOOL)
s2v = amin(seed2m, sc24, (1, 1, N, N))
s2r, s2c = split(s2v, c32h)
win2, fl2, off2r, off2c = getwin(s2r, s2c)
fl2c = stampback(fl2, off2r, off2c)
floods = n("Add", [fl1c, fl2c], (1, 1, N, N), F16)
VF = n("Add", [V, n("Mul", [floods, c100h], (1, 1, N, N), F16)],
       (1, 1, N, N), F16)
VFp = n("Pad", [VF, padHW1], (1, 1, N + 1, N + 1), F16)

DIH = [("id",  lambda r, c: (r, c)),
       ("r90", lambda r, c: (c, sneg(r))),
       ("r180", lambda r, c: (sneg(r), sneg(c))),
       ("r270", lambda r, c: (sneg(c), r)),
       ("fh",  lambda r, c: (r, sneg(c))),
       ("fv",  lambda r, c: (sneg(r), c)),
       ("fd",  lambda r, c: (c, r)),
       ("fa",  lambda r, c: (sneg(c), sneg(r)))]


def slot(winf, woffr, woffc, active):
    # histogram -> body color
    eq = n("Equal", [winf, pal9], (1, 9, K, K), BOOL)
    eqf = n("Cast", [eq], (1, 9, K, K), F16, to=F16)
    cnts = n("ReduceSum", [eqf, ax23], (1, 9, 1, 1), F16, keepdims=1)
    mx = n("ReduceMax", [cnts], S, F16, axes=[1], keepdims=1)
    isb = n("Equal", [cnts, mx], (1, 9, 1, 1), BOOL)
    bsel = n("Where", [isb, i9, zh], (1, 9, 1, 1), F16)
    body = n("ReduceMax", [bsel], S, F16, axes=[1], keepdims=1)
    wnz = n("Greater", [winf, halfh], (1, 1, K, K), BOOL)
    nb = n("Not", [n("Equal", [winf, body], (1, 1, K, K), BOOL)],
           (1, 1, K, K), BOOL)
    wmark = n("And", [wnz, nb], (1, 1, K, K), BOOL)
    # 3 marker peels
    rels = []
    mm = wmark
    for _ in range(3):
        mv = amin(mm, sc11, (1, 1, K, K))
        mi, mj = split(mv, c16h)
        col = cellr(n("Pad", [winf, padHW1], (1, 1, K + 1, K + 1), F16),
                    mi, mj, K + 1)
        rels.append((ssub(mi, ini([float(R)], np.float16)),
                     ssub(mj, ini([float(R)], np.float16)), col))
        hit = n("Equal", [sc11, mv], (1, 1, K, K), BOOL)
        mm = n("And", [mm, n("Not", [hit], (1, 1, K, K), BOOL)],
               (1, 1, K, K), BOOL)
    # window nz bbox (rel center)
    Rh = ini([float(R)], np.float16)
    b0 = ssub(amin(wnz, i11r, (1, 1, K, K)), Rh)
    b1 = ssub(amax(wnz, i11r, (1, 1, K, K)), Rh)
    b2 = ssub(amin(wnz, i11c, (1, 1, K, K)), Rh)
    b3 = ssub(amax(wnz, i11c, (1, 1, K, K)), Rh)
    # candidates
    c0 = rels[0][2]
    cm = n("And", [n("Equal", [V, c0], (1, 1, N, N), BOOL),
                   n("Less", [floods, halfh], (1, 1, N, N), BOOL)],
           (1, 1, N, N), BOOL)
    cm = n("And", [cm, nz], (1, 1, N, N), BOOL)
    cv1 = amin(cm, sc24, (1, 1, N, N))
    t1r, t1c = split(cv1, c32h)
    cv2 = amax(cm, sc24, (1, 1, N, N))
    t2r, t2c = split(cv2, c32h)
    # search 8 D x 2 cands
    combos = []
    for dname, D in DIH:
        d0r, d0c = D(rels[0][0], rels[0][1])
        # transformed bbox corners
        cors = [D(b0, b2), D(b0, b3), D(b1, b2), D(b1, b3)]
        rmin = n("Min", [n("Min", [cors[0][0], cors[1][0]], S, F16),
                         n("Min", [cors[2][0], cors[3][0]], S, F16)], S, F16)
        rmax = n("Max", [n("Max", [cors[0][0], cors[1][0]], S, F16),
                         n("Max", [cors[2][0], cors[3][0]], S, F16)], S, F16)
        cmin = n("Min", [n("Min", [cors[0][1], cors[1][1]], S, F16),
                         n("Min", [cors[2][1], cors[3][1]], S, F16)], S, F16)
        cmax = n("Max", [n("Max", [cors[0][1], cors[1][1]], S, F16),
                         n("Max", [cors[2][1], cors[3][1]], S, F16)], S, F16)
        d1 = [D(rels[1][0], rels[1][1]), D(rels[2][0], rels[2][1])]
        for (tr, tc) in ((t1r, t1c), (t2r, t2c)):
            br = ssub(tr, d0r)
            bc = ssub(tc, d0c)
            ok = active
            for kx, (pr, pc) in enumerate(d1):
                py = sadd(br, pr)
                px = sadd(bc, pc)
                rd = cellr(VFp, py, px, N + 1)
                e = n("Equal", [rd, rels[1 + kx][2]], S, BOOL)
                ok = sand(ok, e)
            # bbox in grid
            ok = sand(ok, n("GreaterOrEqual", [sadd(br, rmin), zh], S, BOOL))
            ok = sand(ok, n("LessOrEqual", [sadd(br, rmax), Hgm1], S, BOOL))
            ok = sand(ok, n("GreaterOrEqual", [sadd(bc, cmin), zh], S, BOOL))
            ok = sand(ok, n("LessOrEqual", [sadd(bc, cmax), Wgm1], S, BOOL))
            combos.append((ok, br, bc))
    # first-valid select (reverse fold)
    selr, selc = combos[-1][1], combos[-1][2]
    dsel = ini([float(len(DIH) - 1)], np.float16)
    selv = combos[-1][0]
    seld = dsel
    anyv = combos[-1][0]
    for ci in range(len(combos) - 2, -1, -1):
        ok, br, bc = combos[ci]
        selr = swhere(ok, br, selr)
        selc = swhere(ok, bc, selc)
        seld = swhere(ok, ini([float(ci // 2)], np.float16), seld)
        anyv = n("Or", [anyv, ok], S, BOOL)
    # window variants (order matches DIH)
    fhW = n("Gather", [winf, rev11], (1, 1, K, K), F16, axis=3)
    fvW = n("Gather", [winf, rev11], (1, 1, K, K), F16, axis=2)
    r180W = n("Gather", [fhW, rev11], (1, 1, K, K), F16, axis=2)
    TW = n("Transpose", [winf], (1, 1, K, K), F16, perm=[0, 1, 3, 2])
    Tfv = n("Transpose", [fvW], (1, 1, K, K), F16, perm=[0, 1, 3, 2])
    Tfh = n("Transpose", [fhW], (1, 1, K, K), F16, perm=[0, 1, 3, 2])
    Tr180 = n("Transpose", [r180W], (1, 1, K, K), F16, perm=[0, 1, 3, 2])
    variants = [winf, Tfv, r180W, Tfh, fhW, fvW, TW, Tr180]
    U = variants[-1]
    for di in range(len(variants) - 2, -1, -1):
        isd = n("Equal", [seld, ini([float(di)], np.float16)], S, BOOL)
        U = n("Where", [isd, variants[di], U], (1, 1, K, K), F16)
    # stamp at base (selr, selc): out(y,x) = U(y-selr-? ...): U center at
    # (R,R) maps to base+0 -> offset = sel - R
    offr = ssub(selr, ini([float(R)], np.float16))
    offc = ssub(selc, ini([float(R)], np.float16))
    gate = n("Cast", [anyv], S, F16, to=F16)
    Ug = n("Mul", [U, gate], (1, 1, K, K), F16)
    return stampback(Ug, offr, offc)


one_t = ini([1.0], np.float16)
actT = n("Greater", [one_t, zh], (1,), BOOL)   # constant true
st1 = slot(win1, off1r, off1c, actT)
st2 = slot(win2, off2r, off2c, act2)
out = n("Max", [st1, st2], (1, 1, N, N), F16)

V1 = n("Add", [out, occh0], (1, 1, N, N), F16)
Vfin = n("Mul", [V1, occh0], (1, 1, N, N), F16)
Vpad = n("Pad", [Vfin, padout], (1, 1, 30, 30), F16)
n("Equal", [Vpad, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task018",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task018_repose.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task018_repose.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task018.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            o = sess.run(None, {"input": onehot(ex["input"])})[0]
            if not (o.astype(np.float32) == onehot(ex["output"])).all():
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task018_repose.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()

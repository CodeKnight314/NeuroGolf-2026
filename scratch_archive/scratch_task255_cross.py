"""task255: cross-structure repaint (rule reverse-engineered from the
banked fleet model, hidden-exact; numpy replica /tmp/ng/solve255_banked.py
265/265). Trunk = max-area all-empty rect (h 3..15 x L {26,30}, both
orientations); arms = grid-edge rows/cols empty through the trunk's far
boundary; erode by 1 (grid edges exempt); paint 3 on empty cells.

Golf vs banked (362202): separable sweep convs (no 2D ones kernels:
13104 -> ~600 params), rows (x) cols outer-product extent (no 51
ConvTranspose 30x30 paint-backs), scalar boundary cols + masked-sum arm
tests (no CumSum 30x30 chains), 1D erosions, pal-Equal assembly (no
channel concat / 30x30 casts). Assumes grids exactly 30x30 (265/265
visible; banked's arm logic hardcodes 30 too).
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
BOOL = TP.BOOL
nodes, inits, vinfo = [], [], []
cnt_ = 0
N = 30
HS = list(range(3, 16))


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
oneh = ini([1.0], np.float16)
zeroh = ini([0.0], np.float16)
halfh = ini([0.5], np.float16)
c3h = ini([3.0], np.float16)
c30h = ini([30.0], np.float16)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1),
          np.float16)
cidx = ini(np.arange(N, dtype=np.float16).reshape(1, 1, 1, N),
           np.float16)
ridx = ini(np.arange(N, dtype=np.float16).reshape(1, 1, N, 1),
           np.float16)
cidxrev = ini((N - np.arange(N, dtype=np.float16)).reshape(1, 1, 1, N),
              np.float16)
ridxrev = ini((N - np.arange(N, dtype=np.float16)).reshape(1, 1, N, 1),
              np.float16)

# --- extraction: V plane, empty/occupied masks (30x30 assumption) ---
V = n("Conv", ["input", arangeW], (1, 1, N, N))
Vh = n("Cast", [V], (1, 1, N, N), F16, to=F16)
m0b = n("Equal", [Vh, zeroh], (1, 1, N, N), BOOL)
m0h = n("Cast", [m0b], (1, 1, N, N), F16, to=F16)
moh = n("Sub", [oneh, m0h], (1, 1, N, N), F16)

# --- separable run bases ---
k1x26 = ini(np.ones((1, 1, 1, 26), np.float16), np.float16)
k1x30 = ini(np.ones((1, 1, 1, 30), np.float16), np.float16)
k26x1 = ini(np.ones((1, 1, 26, 1), np.float16), np.float16)
k30x1 = ini(np.ones((1, 1, 30, 1), np.float16), np.float16)
row26 = n("Conv", [moh, k1x26], (1, 1, N, 5), F16)
row30 = n("Conv", [moh, k1x30], (1, 1, N, 1), F16)
col26 = n("Conv", [moh, k26x1], (1, 1, 5, N), F16)
col30 = n("Conv", [moh, k30x1], (1, 1, 1, N), F16)

khx1 = {h: ini(np.ones((1, 1, h, 1), np.float16), np.float16)
        for h in HS}
k1xw = {w: ini(np.ones((1, 1, 1, w), np.float16), np.float16)
        for w in HS}

# --- sweep: per template fired-scalar + row/col det vectors ---
smaxes = []
tinfo = {}
for orient in ("H", "V"):
    for h in HS:
        for L in (26, 30):
            if orient == "H":
                base = row26 if L == 26 else row30
                Wd = 5 if L == 26 else 1
                Hd = N - h + 1
                cshape = (1, 1, Hd, Wd)
                cnt = n("Conv", [moh if False else base, khx1[h]],
                        cshape, F16)
            else:
                base = col26 if L == 26 else col30
                Hd = 5 if L == 26 else 1
                Wd = N - h + 1
                cshape = (1, 1, Hd, Wd)
                cnt = n("Conv", [base, k1xw[h]], cshape, F16)
            rmin = n("ReduceMin", [cnt], (1, 1, cshape[2], 1), F16,
                     axes=[3], keepdims=1)
            rb = n("Less", [rmin, halfh], (1, 1, cshape[2], 1), BOOL)
            r16 = n("Cast", [rb], (1, 1, cshape[2], 1), F16, to=F16)
            cmin = n("ReduceMin", [cnt], (1, 1, 1, cshape[3]), F16,
                     axes=[2], keepdims=1)
            cb = n("Less", [cmin, halfh], (1, 1, 1, cshape[3]), BOOL)
            c16 = n("Cast", [cb], (1, 1, 1, cshape[3]), F16, to=F16)
            fmin = n("ReduceMin", [rmin], (1, 1, 1, 1), F16,
                     axes=[2], keepdims=1)
            fb = n("Less", [fmin, halfh], (1, 1, 1, 1), BOOL)
            f16_ = n("Cast", [fb], (1, 1, 1, 1), F16, to=F16)
            if orient == "H":
                area = h * L
            else:
                area = h * L
            areac = ini([float(area)], np.float16)
            smax = n("Mul", [f16_, areac], (1, 1, 1, 1), F16)
            smaxes.append(smax)
            tinfo[(orient, h, L)] = dict(r16=r16, c16=c16, smax=smax,
                                         cshape=cshape)

mm = smaxes[0]
for s in smaxes[1:]:
    mm = n("Max", [mm, s], (1, 1, 1, 1), F16)

# --- winner gating + coverage vectors ---
HrowsU = HcolsU26 = HcolsU30 = None
VcolsU = VrowsU26 = VrowsU30 = None
for orient in ("H", "V"):
    for h in HS:
        sels = {}
        for L in (26, 30):
            d = tinfo[(orient, h, L)]
            win = n("Equal", [d["smax"], mm], (1, 1, 1, 1), BOOL)
            win16 = n("Cast", [win], (1, 1, 1, 1), F16, to=F16)
            cs = d["cshape"]
            rsel = n("Mul", [d["r16"], win16], (1, 1, cs[2], 1), F16)
            csel = n("Mul", [d["c16"], win16], (1, 1, 1, cs[3]), F16)
            sels[L] = (rsel, csel)
        if orient == "H":
            # rows: same shape for both L -> merge, one CT(h,1)
            rs = n("Max", [sels[26][0], sels[30][0]],
                   (1, 1, N - h + 1, 1), F16)
            rcov = n("ConvTranspose", [rs, khx1[h]], (1, 1, N, 1), F16)
            HrowsU = rcov if HrowsU is None else \
                n("Max", [HrowsU, rcov], (1, 1, N, 1), F16)
            HcolsU26 = sels[26][1] if HcolsU26 is None else \
                n("Max", [HcolsU26, sels[26][1]], (1, 1, 1, 5), F16)
            HcolsU30 = sels[30][1] if HcolsU30 is None else \
                n("Max", [HcolsU30, sels[30][1]], (1, 1, 1, 1), F16)
        else:
            cssel = n("Max", [sels[26][1], sels[30][1]],
                      (1, 1, 1, N - h + 1), F16)
            ccov = n("ConvTranspose", [cssel, k1xw[h]], (1, 1, 1, N),
                     F16)
            VcolsU = ccov if VcolsU is None else \
                n("Max", [VcolsU, ccov], (1, 1, 1, N), F16)
            VrowsU26 = sels[26][0] if VrowsU26 is None else \
                n("Max", [VrowsU26, sels[26][0]], (1, 1, 5, 1), F16)
            VrowsU30 = sels[30][0] if VrowsU30 is None else \
                n("Max", [VrowsU30, sels[30][0]], (1, 1, 1, 1), F16)

Hc26 = n("ConvTranspose", [HcolsU26, k1x26], (1, 1, 1, N), F16)
Hc30 = n("ConvTranspose", [HcolsU30, k1x30], (1, 1, 1, N), F16)
HcolsU = n("Max", [Hc26, Hc30], (1, 1, 1, N), F16)
Vr26 = n("ConvTranspose", [VrowsU26, k26x1], (1, 1, N, 1), F16)
Vr30 = n("ConvTranspose", [VrowsU30, k30x1], (1, 1, N, 1), F16)
VrowsU = n("Max", [Vr26, Vr30], (1, 1, N, 1), F16)

rows_any = n("Max", [HrowsU, VrowsU], (1, 1, N, 1), F16)
cols_any = n("Max", [HcolsU, VcolsU], (1, 1, 1, N), F16)

# --- main mark: outer of 1D erosions (pad-1: edges exempt) ---
k3v = ini(np.ones((1, 1, 3, 1), np.float16), np.float16)
k3h_ = ini(np.ones((1, 1, 1, 3), np.float16), np.float16)
c3f = ini([3.0], np.float16)
padv = ini([0, 0, 1, 0, 0, 0, 1, 0], np.int64)
padh = ini([0, 0, 0, 1, 0, 0, 0, 1], np.int64)


def erode1d(v, vert):
    if vert:
        p = n("Pad", [v, padv, oneh], (1, 1, N + 2, 1), F16)
        s = n("Conv", [p, k3v], (1, 1, N, 1), F16)
        e = n("Equal", [s, c3f], (1, 1, N, 1), BOOL)
        return n("Cast", [e], (1, 1, N, 1), F16, to=F16)
    p = n("Pad", [v, padh, oneh], (1, 1, 1, N + 2), F16)
    s = n("Conv", [p, k3h_], (1, 1, 1, N), F16)
    e = n("Equal", [s, c3f], (1, 1, 1, N), BOOL)
    return n("Cast", [e], (1, 1, 1, N), F16, to=F16)


rowsE = erode1d(rows_any, True)
colsE = erode1d(cols_any, False)
mmain = n("Mul", [rowsE, colsE], (1, 1, N, N), F16)

# --- orientation + boundary scalars ---
nrows = n("ReduceSum", [rows_any], (1, 1, 1, 1), F16, keepdims=1,
          noop_with_empty_axes=0)
ncols = n("ReduceSum", [cols_any], (1, 1, 1, 1), F16, keepdims=1,
          noop_with_empty_axes=0)
vb = n("GreaterOrEqual", [nrows, ncols], (1, 1, 1, 1), BOOL)
v16 = n("Cast", [vb], (1, 1, 1, 1), F16, to=F16)
h16 = n("Sub", [oneh, v16], (1, 1, 1, 1), F16)

c1 = n("ReduceMax", [n("Mul", [cols_any, cidx], (1, 1, 1, N), F16)],
       (1, 1, 1, 1), F16, keepdims=1)
w0 = n("ReduceMax", [n("Mul", [cols_any, cidxrev], (1, 1, 1, N), F16)],
       (1, 1, 1, 1), F16, keepdims=1)
c0 = n("Sub", [c30h, w0], (1, 1, 1, 1), F16)
r1 = n("ReduceMax", [n("Mul", [rows_any, ridx], (1, 1, N, 1), F16)],
       (1, 1, 1, 1), F16, keepdims=1)
h0 = n("ReduceMax", [n("Mul", [rows_any, ridxrev], (1, 1, N, 1), F16)],
       (1, 1, 1, 1), F16, keepdims=1)
r0 = n("Sub", [c30h, h0], (1, 1, 1, 1), F16)

sl29 = ini([29], np.int64)
sl30 = ini([30], np.int64)
sl0 = ini([0], np.int64)
sl1 = ini([1], np.int64)
ax3i = ini([3], np.int64)
ax2i = ini([2], np.int64)
touchR = n("Slice", [cols_any, sl29, sl30, ax3i], (1, 1, 1, 1), F16)
touchL = n("Slice", [cols_any, sl0, sl1, ax3i], (1, 1, 1, 1), F16)
touchB = n("Slice", [rows_any, sl29, sl30, ax2i], (1, 1, 1, 1), F16)
touchT = n("Slice", [rows_any, sl0, sl1, ax2i], (1, 1, 1, 1), F16)


# --- arms: masked-sum emptiness tests + erode + gate; fills ---
def arm(idxv, bnd, ge, vert, touch, gate):
    # mask: idx <= bnd (ge=False) or idx >= bnd (ge=True)
    shp = (1, 1, 1, N) if not vert else (1, 1, N, 1)
    op = "GreaterOrEqual" if ge else "LessOrEqual"
    mb = n(op, [idxv, bnd], shp, BOOL)
    m16 = n("Cast", [mb], shp, F16, to=F16)
    prod = n("Mul", [moh, m16], (1, 1, N, N), F16)
    axt = ax3i if not vert else ax2i
    vshape = (1, 1, N, 1) if not vert else (1, 1, 1, N)
    s = n("ReduceSum", [prod, axt], vshape, F16, keepdims=1)
    ab = n("Equal", [s, zeroh], vshape, BOOL)
    a16 = n("Cast", [ab], vshape, F16, to=F16)
    ae = erode1d(a16, not vert)
    ag = n("Mul", [ae, gate], vshape, F16)
    # fill: mask minus boundary-index unless extent touches that edge
    eqb = n("Equal", [idxv, bnd], shp, BOOL)
    eq16 = n("Cast", [eqb], shp, F16, to=F16)
    notouch = n("Sub", [oneh, touch], (1, 1, 1, 1), F16)
    sub = n("Mul", [eq16, notouch], shp, F16)
    fill = n("Sub", [m16, sub], shp, F16)
    return n("Mul", [ag, fill], (1, 1, N, N), F16)


mkL = arm(cidx, c1, False, False, touchR, v16)
mkR = arm(cidx, c0, True, False, touchL, v16)
mkT = arm(ridx, r1, False, True, touchB, h16)
mkB = arm(ridx, r0, True, True, touchT, h16)

mk1 = n("Max", [mkL, mkR], (1, 1, N, N), F16)
mk2 = n("Max", [mkT, mkB], (1, 1, N, N), F16)
mk3 = n("Max", [mk1, mk2], (1, 1, N, N), F16)
mark = n("Max", [mmain, mk3], (1, 1, N, N), F16)

# --- assembly: paint 3 on empty marked cells ---
fill3 = n("Mul", [mark, m0h], (1, 1, N, N), F16)
f3 = n("Mul", [fill3, c3h], (1, 1, N, N), F16)
V2 = n("Add", [Vh, f3], (1, 1, N, N), F16)
n("Equal", [V2, pal], (1, 10, N, N), BOOL, out="output")

graph = H.make_graph(
    nodes, "task255",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task255_cross.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task255_cross.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task255.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task255_cross.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()

"""task101: key pattern (1-cells + one/two 2-anchor comps) stamped at each
field 2-block, scaled by f = block_side/anchor_side (1..3). Two anchors ->
block stamps only if mate block at p + f*delta. Verified 266/266 numpy.

ONNX: 17x21 crop (all 266 grids <= 17x21). Field/key 2s split by 3x3
dilation of 1s (+1 propagation step). a1/a2 from score-plane min/max over
comp top-lefts. Exact size-f top-lefts: tl & full_f & ~full_{f+1} with
dynamic anchor-shaped shifts (double Gather). Pair check = Gather shift by
f*delta (delta=(0,0) when single anchor -> mate=self). Stamping = grouped
runtime-weight Conv: W[f][i,j] = key1(a1 + floor((14-i)/f, (14-j)/f)),
29x29, X = anchor maps. Finish: V = occ + (1|stamp) + 2*twos, pal+1 Equal.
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
NR, NC = 17, 21
R = 12
D = 2 * R + 1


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


E17 = ini(np.eye(NR, 30, dtype=np.float32))
E21 = ini(np.eye(NC, 30, dtype=np.float32))
sel1 = ini(np.eye(10, dtype=np.float32)[1])
sel2 = ini(np.eye(10, dtype=np.float32)[2])
all10 = ini(np.ones(10, dtype=np.float32))
onex = ini([1.0])
half = ini([0.5])
zf = ini([0.0])
onef = ini([1.0])
twof = ini([2.0])
c32 = ini([32.0])
rsent = ini([float(NR)])
csent = ini([float(NC)])
i17f = ini(np.arange(NR, dtype=np.float32))
i21f = ini(np.arange(NC, dtype=np.float32))
score = ini((np.arange(NR, dtype=np.float16).reshape(NR, 1) * 32
             + np.arange(NC, dtype=np.float16)).reshape(1, 1, NR, NC),
            np.float16)
halfh = ini([0.5], np.float16)
bigh = ini([10000.0], np.float16)
neg1h = ini([-1.0], np.float16)
padHW1 = ini([0, 0, 0, 0, 0, 0, 1, 1], np.int64)
padH1 = ini([0, 0, 0, 0, 0, 0, 1, 0], np.int64)
padW1 = ini([0, 0, 0, 0, 0, 0, 0, 1], np.int64)
padout = ini([0, 0, 0, 0, 0, 0, 30 - NR, 30 - NC], np.int64)
pal1 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1),
           np.float16)


def ext(sel, out=None):
    return n("Einsum", [E17, "input", E21, sel, onex], (1, 1, NR, NC),
             equation="ih,bchw,jw,c,x->bxij", out=out)


O1 = ext(sel1)
O2 = ext(sel2)
Occ = ext(all10)
ones = n("Greater", [O1, half], (1, 1, NR, NC), BOOL)
twos = n("Greater", [O2, half], (1, 1, NR, NC), BOOL)
occb = n("Greater", [Occ, half], (1, 1, NR, NC), BOOL)

# --- key/field classification ---
near1f = n("MaxPool", [O1], (1, 1, NR, NC), kernel_shape=[3, 3],
           pads=[1, 1, 1, 1])
near1 = n("Greater", [near1f, half], (1, 1, NR, NC), BOOL)
seed = n("And", [twos, near1], (1, 1, NR, NC), BOOL)
seedf = n("Cast", [seed], (1, 1, NR, NC), F16, to=F16)
seedd = n("MaxPool", [seedf], (1, 1, NR, NC), F16, kernel_shape=[3, 3],
          pads=[1, 1, 1, 1])
seeddb = n("Greater", [seedd, halfh], (1, 1, NR, NC), BOOL)
keytwos = n("And", [twos, seeddb], (1, 1, NR, NC), BOOL)
nkey = n("Not", [keytwos], (1, 1, NR, NC), BOOL)
field2 = n("And", [twos, nkey], (1, 1, NR, NC), BOOL)


def shdown(x, dr, dc):  # result(p) = x(p - (dr,dc)), zeros in
    p = ini([0, 0, dr, dc, 0, 0, -dr, -dc], np.int64)
    return n("Pad", [x, p], (1, 1, NR, NC), BOOL)


def topleft(x):
    u = shdown(x, 1, 0)
    le = shdown(x, 0, 1)
    nu = n("Not", [u], (1, 1, NR, NC), BOOL)
    nl = n("Not", [le], (1, 1, NR, NC), BOOL)
    a = n("And", [x, nu], (1, 1, NR, NC), BOOL)
    return n("And", [a, nl], (1, 1, NR, NC), BOOL)


tlf = topleft(field2)
tlk = topleft(keytwos)

# --- a1 / a2 scalars (score = 32r + c over key-comp top-lefts) ---
s1 = n("Where", [tlk, score, bigh], (1, 1, NR, NC), F16)
s2 = n("Where", [tlk, score, neg1h], (1, 1, NR, NC), F16)
a1sh = n("ReduceMin", [s1], (1, 1, 1, 1), F16, axes=[2, 3], keepdims=1)
a2sh = n("ReduceMax", [s2], (1, 1, 1, 1), F16, axes=[2, 3], keepdims=1)
a1s = n("Cast", [a1sh], (1, 1, 1, 1), F32, to=F32)
a2s = n("Cast", [a2sh], (1, 1, 1, 1), F32, to=F32)


def split(s):
    r = n("Floor", [n("Div", [s, c32], (1, 1, 1, 1))], (1, 1, 1, 1))
    c = n("Sub", [s, n("Mul", [r, c32], (1, 1, 1, 1))], (1, 1, 1, 1))
    return r, c


a1r, a1c = split(a1s)
a2r, a2c = split(a2s)
dlr = n("Sub", [a2r, a1r], (1, 1, 1, 1))
dlc = n("Sub", [a2c, a1c], (1, 1, 1, 1))

# --- anchor shape flags via scalar gathers on padded keytwos ---
ktp = n("Pad", [keytwos, padHW1], (1, 1, NR + 1, NC + 1), BOOL)
sh1 = ini([1], np.int64)


def cell(plane, rf, cf):  # bool scalar at dynamic (rf, cf)
    ri = n("Cast", [n("Reshape", [rf, sh1], (1,))], (1,), I64, to=I64)
    ci = n("Cast", [n("Reshape", [cf, sh1], (1,))], (1,), I64, to=I64)
    g1 = n("Gather", [plane, ri], (1, 1, 1, NC + 1), BOOL, axis=2)
    return n("Gather", [g1, ci], (1, 1, 1, 1), BOOL, axis=3)


a1rp1 = n("Add", [a1r, onef], (1, 1, 1, 1))
a1cp1 = n("Add", [a1c, onef], (1, 1, 1, 1))
kh2b = cell(ktp, a1rp1, a1c)
kw2b = cell(ktp, a1r, a1cp1)
kh2 = n("Cast", [kh2b], (1, 1, 1, 1), F32, to=F32)
kw2 = n("Cast", [kw2b], (1, 1, 1, 1), F32, to=F32)
khs = n("Add", [onef, kh2], (1, 1, 1, 1))   # anchor height 1|2
kws = n("Add", [onef, kw2], (1, 1, 1, 1))   # anchor width  1|2

# --- dynamic shifts on padded planes (sentinel row NR / col NC = zero) ---


def idxvec(iota, off, sentf, m):  # iota + off, OOR -> sentinel, i64 (m,)
    o1 = n("Reshape", [off, sh1], (1,))
    a = n("Add", [iota, o1], (m,))
    lt = n("Less", [a, zf], (m,), BOOL)
    w = n("Where", [lt, sentf, a], (m,))
    mn = n("Min", [w, sentf], (m,))
    return n("Cast", [mn], (m,), I64, to=I64)


# full_f built from afull = field2 & shifted-by-(kh-1, kw-1)
# all shifts use NEGATIVE row/col offsets in gather-index space:
# result(p) = x(p + off) needs idx = iota + off; we want result(p) =
# x(p) AND x(p + d) for window growth downward/rightward -> idx = iota + d.
def dsh(x, dr_f, dc_f):  # result(p) = x(p_r + dr, p_c + dc) on (NR,NC) bool
    xp = n("Pad", [x, padHW1], (1, 1, NR + 1, NC + 1), BOOL)
    ir = idxvec(i17f, dr_f, rsent, NR)
    g1 = n("Gather", [xp, ir], (1, 1, NR, NC + 1), BOOL, axis=2)
    ic = idxvec(i21f, dc_f, csent, NC)
    return n("Gather", [g1, ic], (1, 1, NR, NC), BOOL, axis=3)


def dshv(x, dr_f, prepad=None):  # vertical-only shift
    xp = prepad or n("Pad", [x, padH1], (1, 1, NR + 1, NC), BOOL)
    ir = idxvec(i17f, dr_f, rsent, NR)
    return n("Gather", [xp, ir], (1, 1, NR, NC), BOOL, axis=2)


def dshh(x, dc_f, prepad=None):  # horizontal-only shift
    xp = prepad or n("Pad", [x, padW1], (1, 1, NR, NC + 1), BOOL)
    ic = idxvec(i21f, dc_f, csent, NC)
    return n("Gather", [xp, ic], (1, 1, NR, NC), BOOL, axis=3)


khm1 = n("Sub", [khs, onef], (1, 1, 1, 1))
kwm1 = n("Sub", [kws, onef], (1, 1, 1, 1))
kh2x = n("Mul", [khs, twof], (1, 1, 1, 1))
kw2x = n("Mul", [kws, twof], (1, 1, 1, 1))

af0 = dsh(field2, khm1, kwm1)
afull = n("And", [field2, af0], (1, 1, NR, NC), BOOL)
afp = n("Pad", [afull, padH1], (1, 1, NR + 1, NC), BOOL)
v2 = n("And", [afull, dshv(afull, khs, prepad=afp)], (1, 1, NR, NC), BOOL)
full2 = n("And", [v2, dshh(v2, kws)], (1, 1, NR, NC), BOOL)
v3 = n("And", [v2, dshv(afull, kh2x, prepad=afp)], (1, 1, NR, NC), BOOL)
v3p = n("Pad", [v3, padW1], (1, 1, NR, NC + 1), BOOL)
h3a = n("And", [v3, dshh(v3, kws, prepad=v3p)], (1, 1, NR, NC), BOOL)
full3 = n("And", [h3a, dshh(v3, kw2x, prepad=v3p)], (1, 1, NR, NC), BOOL)

nf2 = n("Not", [full2], (1, 1, NR, NC), BOOL)
nf3 = n("Not", [full3], (1, 1, NR, NC), BOOL)
tl1 = n("And", [tlf, nf2], (1, 1, NR, NC), BOOL)
t2a = n("And", [tlf, full2], (1, 1, NR, NC), BOOL)
tl2 = n("And", [t2a, nf3], (1, 1, NR, NC), BOOL)
tl3 = n("And", [tlf, full3], (1, 1, NR, NC), BOOL)

# --- pair check + anchor maps A_f ---
onesp = n("Pad", [ones, padHW1], (1, 1, NR + 1, NC + 1), BOOL)
fconsts = [onef, twof, ini([3.0])]
amaps = []
for f, tlx in zip(range(1, 4), (tl1, tl2, tl3)):
    fdr = n("Mul", [dlr, fconsts[f - 1]], (1, 1, 1, 1))
    fdc = n("Mul", [dlc, fconsts[f - 1]], (1, 1, 1, 1))
    mate = dsh(tlx, fdr, fdc)
    amaps.append(n("And", [tlx, mate], (1, 1, NR, NC), BOOL))
Ab = n("Concat", amaps, (1, 3, NR, NC), BOOL, axis=1)
Af = n("Cast", [Ab], (1, 3, NR, NC), F32, to=F32)

# --- kernels: W_f[i,j] = key1(a1 + floor((R-i)/f)) ---
kparts = []
for f in range(1, 4):
    tbl = ini(np.floor((R - np.arange(D)) / f).astype(np.float32))
    ir = idxvec(tbl, a1r, rsent, D)
    ic = idxvec(tbl, a1c, csent, D)
    g1 = n("Gather", [onesp, ir], (1, 1, D, NC + 1), BOOL, axis=2)
    kparts.append(n("Gather", [g1, ic], (1, 1, D, D), BOOL, axis=3))
Kb = n("Concat", kparts, (1, 3, D, D), BOOL, axis=1)
Kf = n("Cast", [Kb], (1, 3, D, D), F32, to=F32)

conv = n("Conv", [Af, Kf], (1, 1, NR, NC), pads=[R, R, R, R])
st = n("Greater", [conv, half], (1, 1, NR, NC), BOOL)

# --- finish: V = occ + (ones|st&empty) + 2*twos; pal+1 Equal ---
nones = n("Not", [ones], (1, 1, NR, NC), BOOL)
ntwos = n("Not", [twos], (1, 1, NR, NC), BOOL)
emp = n("And", [n("And", [occb, nones], (1, 1, NR, NC), BOOL), ntwos],
        (1, 1, NR, NC), BOOL)
stp = n("And", [st, emp], (1, 1, NR, NC), BOOL)
oo = n("Or", [ones, stp], (1, 1, NR, NC), BOOL)
oof = n("Cast", [oo], (1, 1, NR, NC), F16, to=F16)
occh = n("Cast", [Occ], (1, 1, NR, NC), F16, to=F16)
twoh = n("Cast", [O2], (1, 1, NR, NC), F16, to=F16)
twoh2 = n("Add", [twoh, twoh], (1, 1, NR, NC), F16)
V0 = n("Add", [occh, oof], (1, 1, NR, NC), F16)
V = n("Add", [V0, twoh2], (1, 1, NR, NC), F16)
Vp = n("Pad", [V, padout], (1, 1, 30, 30), F16)
n("Equal", [Vp, pal1], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task101",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task101_keystamp.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task101_keystamp.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task101.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task101_keystamp.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()

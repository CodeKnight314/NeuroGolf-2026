"""task005: complete 3x3 template shape (color T) + partial fragments in up to
8 directions at center+4d; output = template + full template-pattern stamps in
each fragment's color at centers +4kd (k>=1), continuing while the 3x3 box
still intersects the 21x21 grid (centers may be 1 off-grid), clipped.
Verified 266/266 numpy. T = max-count color among colors with bbox <= 3x3.

Net: profiles+ArgMax bbox battery -> T, (tr,tc); IV value plane (Conv vals);
P kernel = dynamic 3-axis Slice of input; fragment colors = 8 tiny slices of
padded IV + ReduceMax; ray driver D built from broadcast pieces (axis rays =
uz*hv + vv*vz outer products on mod-4-gated sign vectors; diagonal rays
overlaid via Where(Equal(ciota, r-/+u-target), dvals, .) — f16 Where is
ORT-CPU-supported, bool Where is NOT); stamps = ConvTranspose(D, P);
Vfull = Max(IV+sentinel-const, V); Equal(palette) bool output free.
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


ax2 = ini([2], np.int64); ax3 = ini([3], np.int64)
ax123 = ini([1, 2, 3], np.int64); ax23 = ini([2, 3], np.int64)
half = ini([0.5]); c1f = ini([1.0])
c3i = ini(np.array(3, np.int64).reshape(1, 1, 1, 1), np.int64)
shp1 = ini([1], np.int64)
e133 = ini([1, 3, 3], np.int64)
e33 = ini([3, 3], np.int64)
vals10 = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1))
nzmask = ini(np.array([0] + [1] * 9, np.float32).reshape(1, 10, 1, 1))
padspec = ini([0, 0, 4, 4, 0, 0, 4, 4], np.int64)
riota = ini(np.arange(-1, 30, dtype=np.float16).reshape(1, 1, 31, 1), np.float16)
ciota = ini(np.arange(-1, 30, dtype=np.float16).reshape(1, 1, 1, 31), np.float16)
rokb = ini((np.arange(-1, 30) <= 21).reshape(1, 1, 31, 1), bool)
cokb = ini((np.arange(-1, 30) <= 21).reshape(1, 1, 1, 31), bool)
sent = 100.0 * ((np.arange(30)[:, None] > 20) | (np.arange(30)[None, :] > 20))
sent2d = ini(sent.reshape(1, 1, 30, 30), np.float16)
zeroh = ini(np.array(0, np.float16).reshape(1, 1, 1, 1), np.float16)
quarterh = ini([0.25], np.float16); fourh = ini([4.0], np.float16)
pal = ini(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)

# --- A: per-color bbox battery -> template color T ---
rprof = n("ReduceSum", ["input", ax3], (1, 10, 30, 1), keepdims=1)
cprof = n("ReduceSum", ["input", ax2], (1, 10, 1, 30), keepdims=1)
rocb = n("Greater", [rprof, half], (1, 10, 30, 1), BOOL)
rocf = n("Cast", [rocb], (1, 10, 30, 1), F16, to=F16)
cocb = n("Greater", [cprof, half], (1, 10, 1, 30), BOOL)
cocf = n("Cast", [cocb], (1, 10, 1, 30), F16, to=F16)
rmin = n("ArgMax", [rocf], (1, 10, 1, 1), I64, axis=2, keepdims=1)
rmax = n("ArgMax", [rocf], (1, 10, 1, 1), I64, axis=2, keepdims=1,
         select_last_index=1)
cmin = n("ArgMax", [cocf], (1, 10, 1, 1), I64, axis=3, keepdims=1)
cmax = n("ArgMax", [cocf], (1, 10, 1, 1), I64, axis=3, keepdims=1,
         select_last_index=1)
rspan = n("Sub", [rmax, rmin], (1, 10, 1, 1), I64)
cspan = n("Sub", [cmax, cmin], (1, 10, 1, 1), I64)
rsm = n("Less", [rspan, c3i], (1, 10, 1, 1), BOOL)
csm = n("Less", [cspan, c3i], (1, 10, 1, 1), BOOL)
sm = n("And", [rsm, csm], (1, 10, 1, 1), BOOL)
smf = n("Cast", [sm], (1, 10, 1, 1), to=TP.FLOAT)
cnt_ = n("ReduceSum", [rprof, ax2], (1, 10, 1, 1), keepdims=1)
sc1 = n("Mul", [cnt_, smf], (1, 10, 1, 1))
sc2 = n("Mul", [sc1, nzmask], (1, 10, 1, 1))
T = n("ArgMax", [sc2], (1, 1, 1, 1), I64, axis=1, keepdims=1)
T1 = n("Reshape", [T, shp1], (1,), I64)

# --- B: template geometry ---
rminT = n("Gather", [rmin, T1], (1, 1, 1, 1), I64, axis=1)
cminT = n("Gather", [cmin, T1], (1, 1, 1, 1), I64, axis=1)
tr0 = n("Reshape", [rminT, shp1], (1,), I64)
tc0 = n("Reshape", [cminT, shp1], (1,), I64)
tr0f = n("Cast", [rminT], (1, 1, 1, 1), to=TP.FLOAT)
tc0f = n("Cast", [cminT], (1, 1, 1, 1), to=TP.FLOAT)
trf = n("Add", [tr0f, c1f], (1, 1, 1, 1))
tcf = n("Add", [tc0f, c1f], (1, 1, 1, 1))
trh = n("Cast", [trf], (1, 1, 1, 1), F16, to=F16)
tch = n("Cast", [tcf], (1, 1, 1, 1), F16, to=F16)

# --- C: value plane ---
IV = n("Conv", ["input", vals10], (1, 1, 30, 30))
IVh = n("Cast", [IV], (1, 1, 30, 30), F16, to=F16)
IVs = n("Add", [IVh, sent2d], (1, 1, 30, 30), F16)
IVpad = n("Pad", [IVh, padspec], (1, 1, 38, 38), F16)

# --- D: pattern kernel P (1,1,3,3) from input window ---
st3 = n("Concat", [T1, tr0, tc0], (3,), I64, axis=0)
en3 = n("Add", [st3, e133], (3,), I64)
PW = n("Slice", ["input", st3, en3, ax123], (1, 1, 3, 3))
Pb = n("Greater", [PW, half], (1, 1, 3, 3), BOOL)
Pk = n("Cast", [Pb], (1, 1, 3, 3), F16, to=F16)

# --- E: fragment colors (8 dirs) from padded IV ---
DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
cdir = {}
for (dr, dc) in DIRS:
    ro = ini(np.array([4 + 4 * dr], np.int64), np.int64)
    co = ini(np.array([4 + 4 * dc], np.int64), np.int64)
    rs_ = n("Add", [tr0, ro], (1,), I64)
    cs_ = n("Add", [tc0, co], (1,), I64)
    st = n("Concat", [rs_, cs_], (2,), I64, axis=0)
    en = n("Add", [st, e33], (2,), I64)
    box = n("Slice", [IVpad, st, en, ax23], (1, 1, 3, 3), F16)
    cdir[(dr, dc)] = n("ReduceMax", [box], (1, 1, 1, 1), F16, axes=[2, 3],
                       keepdims=1)

# --- F: u/v sign and mod-4 pieces ---
u = n("Sub", [riota, trh], (1, 1, 31, 1), F16)
v = n("Sub", [ciota, tch], (1, 1, 1, 31), F16)


def mod4_zero(x, shape):
    q = n("Mul", [x, quarterh], shape, F16)
    f = n("Floor", [q], shape, F16)
    f4 = n("Mul", [f, fourh], shape, F16)
    m = n("Sub", [x, f4], shape, F16)
    return n("Equal", [m, zeroh], shape, BOOL)


u4b = mod4_zero(u, (1, 1, 31, 1))
v4b = mod4_zero(v, (1, 1, 1, 31))
uz = n("Equal", [u, zeroh], (1, 1, 31, 1), BOOL)
up = n("Greater", [u, zeroh], (1, 1, 31, 1), BOOL)
un = n("Less", [u, zeroh], (1, 1, 31, 1), BOOL)
vz = n("Equal", [v, zeroh], (1, 1, 1, 31), BOOL)
vp = n("Greater", [v, zeroh], (1, 1, 1, 31), BOOL)
vn = n("Less", [v, zeroh], (1, 1, 1, 31), BOOL)
# gated f16 sign-lattice vectors
un4 = n("And", [un, u4b], (1, 1, 31, 1), BOOL)
un4g = n("And", [un4, rokb], (1, 1, 31, 1), BOOL)
unf = n("Cast", [un4g], (1, 1, 31, 1), F16, to=F16)
up4 = n("And", [up, u4b], (1, 1, 31, 1), BOOL)
up4g = n("And", [up4, rokb], (1, 1, 31, 1), BOOL)
upf = n("Cast", [up4g], (1, 1, 31, 1), F16, to=F16)
vn4 = n("And", [vn, v4b], (1, 1, 1, 31), BOOL)
vn4g = n("And", [vn4, cokb], (1, 1, 1, 31), BOOL)
vnf = n("Cast", [vn4g], (1, 1, 1, 31), F16, to=F16)
vp4 = n("And", [vp, v4b], (1, 1, 1, 31), BOOL)
vp4g = n("And", [vp4, cokb], (1, 1, 1, 31), BOOL)
vpf = n("Cast", [vp4g], (1, 1, 1, 31), F16, to=F16)
uzg = n("And", [uz, rokb], (1, 1, 31, 1), BOOL)
uzf = n("Cast", [uzg], (1, 1, 31, 1), F16, to=F16)
vzg = n("And", [vz, cokb], (1, 1, 1, 31), BOOL)
vzf = n("Cast", [vzg], (1, 1, 1, 31), F16, to=F16)

# --- G: axis-ray terms + diagonal Where overlays ---
hL = n("Mul", [vnf, cdir[(0, -1)]], (1, 1, 1, 31), F16)
hR = n("Mul", [vpf, cdir[(0, 1)]], (1, 1, 1, 31), F16)
hv = n("Add", [hL, hR], (1, 1, 1, 31), F16)
vU = n("Mul", [unf, cdir[(-1, 0)]], (1, 1, 31, 1), F16)
vD = n("Mul", [upf, cdir[(1, 0)]], (1, 1, 31, 1), F16)
vv = n("Add", [vU, vD], (1, 1, 31, 1), F16)
termA = n("Mul", [uzf, hv], (1, 1, 31, 31), F16)
termB = n("Mul", [vv, vzf], (1, 1, 31, 31), F16)
termAB = n("Add", [termA, termB], (1, 1, 31, 31), F16)
# diag u==v (UL: u<0; DR: u>0): col target = u + tc
d1a = n("Mul", [unf, cdir[(-1, -1)]], (1, 1, 31, 1), F16)
d1b = n("Mul", [upf, cdir[(1, 1)]], (1, 1, 31, 1), F16)
dv1 = n("Add", [d1a, d1b], (1, 1, 31, 1), F16)
tgt1 = n("Add", [u, tch], (1, 1, 31, 1), F16)
E1 = n("Equal", [ciota, tgt1], (1, 1, 31, 31), BOOL)
E1c = n("And", [E1, cokb], (1, 1, 31, 31), BOOL)
W1 = n("Where", [E1c, dv1, termAB], (1, 1, 31, 31), F16)
# diag u==-v (UR: u<0; DL: u>0): col target = tc - u
d2a = n("Mul", [unf, cdir[(-1, 1)]], (1, 1, 31, 1), F16)
d2b = n("Mul", [upf, cdir[(1, -1)]], (1, 1, 31, 1), F16)
dv2 = n("Add", [d2a, d2b], (1, 1, 31, 1), F16)
tgt2 = n("Sub", [tch, u], (1, 1, 31, 1), F16)
E2 = n("Equal", [ciota, tgt2], (1, 1, 31, 31), BOOL)
E2c = n("And", [E2, cokb], (1, 1, 31, 31), BOOL)
D = n("Where", [E2c, dv2, W1], (1, 1, 31, 31), F16)

# --- H: stamps + finish ---
V = n("ConvTranspose", [D, Pk], (1, 1, 30, 30), F16, pads=[2, 2, 1, 1])
Vfull = n("Max", [IVs, V], (1, 1, 30, 30), F16)
n("Equal", [Vfull, pal], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task005",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task005_raystamps.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task005_raystamps.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task005.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task005_raystamps.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

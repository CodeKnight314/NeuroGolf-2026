"""task270: fixed 15x15. Two singleton 'center' cells (color 1 and color 2). Each center grows a
1-cell cross arm (adjacent) in each of the 4 directions where a partner-color cell exists somewhere
along that row/col half-line; partner = 7 for the color-1 center, 3 for the color-2 center. Center
keeps its own color; everything else is cleared. Verified 266/266 numpy.

Lean build (2-channel, both centers batched in channel dim):
- C (1,2,15,15) = color-{1,2} masks; P (1,2,15,15) = partner-{7,3} masks (einsum channel-select+crop).
- centerRow/centerCol = ReduceMax projections (single cell -> its row / col mask).
- colProfile/rowProfile = partners along center's col / row (einsum masked projection, no full product).
- directional has{U,D,L,R} via strict-lower triangular Tl (reused for upper via einsum index swap),
  evaluated at the center index. Arms placed by shifting the center row/col mask (shift matrix Zu,
  reused for down/right via index swap), gated by has*, then outer-product back to a (1,2,15,15) plane.
- V = sum over channel of (C*[1,2] + arms*[7,3]); Vp1=V+1; uint8 Pad to 30x30; Equal vs palette 1..10."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64, U8 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64, TP.UINT8
N = 15
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64, U8: np.uint8}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

E = np.eye(30, dtype=np.float32)[:N]
ini(E, F32, "E")
wc = np.zeros((2, 10), np.float32); wc[0, 1] = 1; wc[1, 2] = 1          # center colors 1,2
wp = np.zeros((2, 10), np.float32); wp[0, 7] = 1; wp[1, 3] = 1          # partner colors 7,3
ini(wc, F32, "wc"); ini(wp, F32, "wp")
Tl = np.tril(np.ones((N, N), np.float32), -1)                          # Tl[a,i]=1 if i<a (strict lower)
Zu = np.zeros((N, N), np.float32)                                      # Zu[a,b]=1 if b==a+1 (shift up)
for a in range(N - 1): Zu[a, a + 1] = 1
ini(Tl, F16, "Tl"); ini(Zu, F16, "Zu")
ini(np.float16(0.0), F16, "zero16")
ini(np.array([1, 2], np.float16).reshape(1, 2), F16, "cvW")
ini(np.array([7, 3], np.float16).reshape(1, 2), F16, "pvW")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.uint8), U8, "pal_u8")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")
ini(np.ones((1, 1, N, N), np.float16), F16, "ones15")
ini([2], I64, "ax2"); ini([3], I64, "ax3")

# ---- center (C) and partner (P) masks, (1,2,N,N) ----
n("Einsum", ["input", "wc", "E", "E"], "Cf", [1, 2, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Einsum", ["input", "wp", "E", "E"], "Pf", [1, 2, N, N], F32, equation="nkij,ck,pi,qj->ncpq")
n("Cast", ["Cf"], "C", [1, 2, N, N], F16, to=F16)
n("Cast", ["Pf"], "P", [1, 2, N, N], F16, to=F16)

# ---- center row / col masks ----
n("ReduceMax", ["C"], "centerRow", [1, 2, N, 1], F16, axes=[3], keepdims=1)
n("ReduceMax", ["C"], "centerCol", [1, 2, 1, N], F16, axes=[2], keepdims=1)

# ---- partner profiles along center's col (by row i) and center's row (by col j) ----
n("Einsum", ["P", "centerCol"], "colProfile", [1, 2, N, 1], F16, equation="ncij,ncyj->nciy")
n("Einsum", ["P", "centerRow"], "rowProfile", [1, 2, 1, N], F16, equation="ncij,nciy->ncyj")

# ---- directional has{U,D,L,R}: prefix-count partners in each half-line, read at center index ----
def gate(prof, axis, isrow, pre):
    # above/left use Tl ("ai"); below/right use Tl transposed ("ia")
    a_shape = [1, 2, N, 1] if isrow else [1, 2, 1, N]
    eqA = "ai,nciy->ncay" if isrow else "aj,ncyj->ncya"
    eqB = "ia,nciy->ncay" if isrow else "ja,ncyj->ncya"
    cmask = "centerRow" if isrow else "centerCol"
    rax = "ax2" if isrow else "ax3"
    n("Einsum", ["Tl", prof], pre + "Aprof", a_shape, F16, equation=eqA)   # partners before center
    n("Einsum", ["Tl", prof], pre + "Bprof", a_shape, F16, equation=eqB)   # partners after center
    n("Mul", [pre + "Aprof", cmask], pre + "Ah", a_shape, F16)
    n("Mul", [pre + "Bprof", cmask], pre + "Bh", a_shape, F16)
    n("ReduceSum", [pre + "Ah", rax], pre + "Asum", [1, 2, 1, 1], F16, keepdims=1)
    n("ReduceSum", [pre + "Bh", rax], pre + "Bsum", [1, 2, 1, 1], F16, keepdims=1)
    n("Greater", [pre + "Asum", "zero16"], pre + "Ab", [1, 2, 1, 1], BOOL); n("Cast", [pre + "Ab"], pre + "Af", [1, 2, 1, 1], F16, to=F16)
    n("Greater", [pre + "Bsum", "zero16"], pre + "Bb", [1, 2, 1, 1], BOOL); n("Cast", [pre + "Bb"], pre + "Bf", [1, 2, 1, 1], F16, to=F16)
    return pre + "Af", pre + "Bf"
hasUf, hasDf = gate("colProfile", 2, True, "V")    # vertical: up(before), down(after)
hasLf, hasRf = gate("rowProfile", 3, False, "H")   # horizontal: left(before), right(after)

# ---- arm placements: shift center mask by 1 (Zu up / Zu^T down), gate, outer-product ----
n("Einsum", ["Zu", "centerRow"], "upRow", [1, 2, N, 1], F16, equation="ab,ncby->ncay")   # row r-1
n("Einsum", ["Zu", "centerRow"], "dnRow", [1, 2, N, 1], F16, equation="ba,ncby->ncay")   # row r+1
n("Mul", ["upRow", hasUf], "upRowg", [1, 2, N, 1], F16); n("Mul", ["dnRow", hasDf], "dnRowg", [1, 2, N, 1], F16)
n("Add", ["upRowg", "dnRowg"], "vertRow", [1, 2, N, 1], F16)
n("Einsum", ["Zu", "centerCol"], "lfCol", [1, 2, 1, N], F16, equation="ab,ncyb->ncya")   # col c-1
n("Einsum", ["Zu", "centerCol"], "rtCol", [1, 2, 1, N], F16, equation="ba,ncyb->ncya")   # col c+1
n("Mul", ["lfCol", hasLf], "lfColg", [1, 2, 1, N], F16); n("Mul", ["rtCol", hasRf], "rtColg", [1, 2, 1, N], F16)
n("Add", ["lfColg", "rtColg"], "horizCol", [1, 2, 1, N], F16)

# ---- value plane folded: outer-product(vertRow,centerCol)+ (centerRow,horizCol) scaled by partner color,
#      plus center scaled by its own color, all channel-contracted in 3 einsums -> (1,1,N,N) directly ----
n("Einsum", ["vertRow", "centerCol", "pvW"], "VarmV", [1, 1, N, N], F16, equation="ncim,ncmj,zc->nzij")
n("Einsum", ["centerRow", "horizCol", "pvW"], "VarmH", [1, 1, N, N], F16, equation="ncim,ncmj,zc->nzij")
n("Einsum", ["C", "cvW"], "Vcenter", [1, 1, N, N], F16, equation="ncij,zc->nzij")
n("Sum", ["Vcenter", "VarmV", "VarmH", "ones15"], "Vp1", [1, 1, N, N], F16)   # V + 1 in one op
n("Cast", ["Vp1"], "Vu8", [1, 1, N, N], U8, to=U8)
n("Pad", ["Vu8", "pad30"], "padded", [1, 1, 30, 30], U8, mode="constant")
n("Equal", ["padded", "pal_u8"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t270", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task270_cross.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task270.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
def oh(g):
    g = np.array(g); a = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(g.shape[0]):
        for c in range(g.shape[1]): a[0, g[r, c], r, c] = 1.0
    return a
ok = 0; bad = []
for i, e in enumerate(ex):
    out = sess.run(None, {"input": oh(e["input"])})[0][0] > 0.0
    exp = np.array(e["output"]); eh = np.zeros((10, 30, 30), bool)
    for r in range(exp.shape[0]):
        for c in range(exp.shape[1]): eh[exp[r, c], r, c] = True
    if np.array_equal(out, eh): ok += 1
    elif len(bad) < 5: bad.append(i)
print(f"ORT exact: {ok}/{len(ex)}  fails {bad}")
res = scorer.evaluate(m, d, run_examples=True)
print(f"cost={res['cost']} params={res['params']} memory={res['memory']} points={res['points']:.3f} ready={res['ready']}")

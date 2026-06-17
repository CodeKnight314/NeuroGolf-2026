"""task358: periodic cross extension (numpy-verified 265/265).

Input = exactly one period (P=3 or 4 contiguous coloured cells) on a
row-arm and a col-arm crossing at a centre; output fills the whole
centre row and centre column with the period-P sequence, bg 0 elsewhere.

Rule (numpy-verified 265/265):
  r0 = argmax_row #nonzero-colour ; c0 = argmax_col #nonzero-colour
  P  = that max count   (= len of the seed on each arm)
  c_lo = leftmost seed col on row r0 ; r_lo = topmost seed row on col c0
  out[r0,c] = in[r0, c_lo + ((c-c_lo) mod P)]   for c in-grid
  out[r,c0] = in[r_lo + ((r-r_lo) mod P), c0]   for r in-grid
  else 0.

Golf vs banked (41676; works on full 30x30 planes, materialises a
(1,10,30,30) `eq` re-one-hot = 9000B + a 3600B f32 + 7 900B planes):
all index math is done on tiny 1-D (30,) arm vectors; the two arms are
placed onto the cross with a SINGLE einsum "ir,ic->rc" (U=[rowmask,
colpat], W=[rowpat,colmask]) so only ONE small 30x30 value plane
(Vcross, f16) exists; the final Equal writes (1,10,30,30) straight to
output (free). Big planes: Vf32 Conv(3600) + nz bool(900)+f16(1800) +
Vcross(1800).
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
M = 30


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


# ---- constants --------------------------------------------------------
w_arange = ini(np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1), np.float32)
pal16 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)
iota = ini(np.arange(M, dtype=np.int64), np.int64)          # (30,)
ax3 = ini([3], np.int64); ax2 = ini([2], np.int64)
sh1 = ini([1], np.int64); sh30 = ini([M], np.int64); sh130 = ini([1, M], np.int64)
half32 = ini(np.float32(1.5), np.float32)
halfg = ini(np.float32(0.5), np.float32)
one16 = ini(np.float16(1.0), np.float16)

# ---- value plane: in-grid colour+1, out-of-grid 0 ---------------------
Vf = n("Conv", ["input", w_arange], (1, 1, M, M), F32)

# ---- nonzero-colour presence mask (V >= 2) ----------------------------
nz_b = n("Greater", [Vf, half32], (1, 1, M, M), BOOL)
nz = n("Cast", [nz_b], (1, 1, M, M), F16, to=F16)
rowcount = n("ReduceSum", [nz, ax3], (1, 1, M, 1), F16, keepdims=1)
colcount = n("ReduceSum", [nz, ax2], (1, 1, 1, M), F16, keepdims=1)

# ---- centre + period --------------------------------------------------
r0 = n("Reshape", [n("ArgMax", [rowcount], (1, 1, 1, 1), I64, axis=2, keepdims=1),
                   sh1], (1,), I64)
c0 = n("Reshape", [n("ArgMax", [colcount], (1, 1, 1, 1), I64, axis=3, keepdims=1),
                   sh1], (1,), I64)
P = n("Cast", [n("Reshape", [n("ReduceMax", [rowcount], (1, 1, 1, 1), F16,
                                axes=[2], keepdims=1), sh1], (1,), F16)],
      (1,), I64, to=I64)

# ---- extract the two arm value vectors (1-D, length 30) ---------------
rv = n("Reshape", [n("Gather", [Vf, r0], (1, 1, 1, M), F32, axis=2), sh30], (M,), F32)
cv = n("Reshape", [n("Gather", [Vf, c0], (1, 1, M, 1), F32, axis=3), sh30], (M,), F32)

# ---- seed left/top edge via ArgMax(first-max) of presence -------------
c_lo = n("ArgMax", [n("Cast", [n("Greater", [rv, half32], (M,), BOOL)], (M,), F32,
                      to=F32)], (1,), I64, axis=0, keepdims=1)
r_lo = n("ArgMax", [n("Cast", [n("Greater", [cv, half32], (M,), BOOL)], (M,), F32,
                      to=F32)], (1,), I64, axis=0, keepdims=1)

# ---- modular indices  idx = lo + ((iota-lo) mod P) --------------------
idxh = n("Add", [n("Mod", [n("Sub", [iota, c_lo], (M,), I64), P], (M,), I64, fmod=0),
                 c_lo], (M,), I64)
idxv = n("Add", [n("Mod", [n("Sub", [iota, r_lo], (M,), I64), P], (M,), I64, fmod=0),
                 r_lo], (M,), I64)

# ---- in-grid arm masks (wmask: cols in-grid on row r0; hmask: rows) ----
wmask = n("Cast", [n("Greater", [rv, halfg], (M,), BOOL)], (M,), F16, to=F16)
hmask = n("Cast", [n("Greater", [cv, halfg], (M,), BOOL)], (M,), F16, to=F16)

# ---- periodic arm patterns (masked to in-grid) ------------------------
rowpat = n("Mul", [n("Cast", [n("Gather", [rv, idxh], (M,), F32, axis=0)], (M,), F16, to=F16),
                   wmask], (M,), F16)
colpat = n("Mul", [n("Cast", [n("Gather", [cv, idxv], (M,), F32, axis=0)], (M,), F16, to=F16),
                   hmask], (M,), F16)

# ---- row/col centre-line indicators -----------------------------------
rowmask = n("Cast", [n("Equal", [iota, r0], (M,), BOOL)], (M,), F16, to=F16)
colmask = n("Cast", [n("Equal", [iota, c0], (M,), BOOL)], (M,), F16, to=F16)
# zero the centre cell out of the column arm (row arm supplies it)
colpat_noc = n("Mul", [colpat, n("Sub", [one16, rowmask], (M,), F16)], (M,), F16)

# ---- in-grid background, OFF the cross, as a separable rank-1 term -----
#   A[r] = (row r in-grid) & (r != r0) ;  B[c] = (col c in-grid) & (c != c0)
A = n("Mul", [hmask, n("Sub", [one16, rowmask], (M,), F16)], (M,), F16)
B = n("Mul", [wmask, n("Sub", [one16, colmask], (M,), F16)], (M,), F16)

# ---- ONE einsum places both arms + background: V[r,c]=sum_i U[i,r]W[i,c]
#   i=0 row arm ; i=1 col arm ; i=2 off-cross in-grid bg (value 1)
U = n("Concat", [n("Reshape", [rowmask, sh130], (1, M), F16),
                 n("Reshape", [colpat_noc, sh130], (1, M), F16),
                 n("Reshape", [A, sh130], (1, M), F16)], (3, M), F16, axis=0)
W = n("Concat", [n("Reshape", [rowpat, sh130], (1, M), F16),
                 n("Reshape", [colmask, sh130], (1, M), F16),
                 n("Reshape", [B, sh130], (1, M), F16)], (3, M), F16, axis=0)
Vfull = n("Einsum", [U, W], (M, M), F16, equation="ir,ic->rc")

# ---- re-one-hot straight to output (free): bg(V=1)->ch0, colour c->ch_c
n("Equal", [Vfull, pal16], (1, 10, M, M), BOOL, out="output")

graph = H.make_graph(
    nodes, "task358",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, M, M))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, M, M))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task358_cross.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task358_cross.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task358.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            exp = onehot(ex["output"])
            if not ((out.astype(np.float32) > 0.0) == (exp > 0.0)).all():
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task358_cross.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

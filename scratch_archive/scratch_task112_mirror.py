"""task112: 4-fold reflection about a 2x2 anchor (numpy-verified 266/266).

Input = one shape (a colour) in one quadrant + a 2x2 block of colour 3
(the anchor). Output = the shape reflected into all 4 quadrants about
the anchor centre (a kaleidoscope); anchor maps to itself.

Rule (266/266, 0 conflicts): anchor bbox = [R0..R0+1, C0..C0+1].
  r' = (2R0+1) - r ,  c' = (2C0+1) - c
  out[r,c] = max( in[r,c], in[r,c'], in[r',c], in[r',c'] )
  (reflections off the 30-canvas contribute 0; result masked to in-grid)

Golf vs banked (43900): reflect the colour+1 value plane Vp by GATHER
with reflected indices idx = S - iota (S=2*lo+1), guarding out-of-canvas
indices to a zero pad column/row; combine the 4 images as two
sequential maxes (via Where, since f16 Max is unsupported locally);
mask to in-grid; Equal -> output (free).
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


def mx(a, b, sh):
    """elementwise max(a,b) via Where (f16 Max unsupported in local ORT)."""
    return n("Where", [n("Greater", [a, b], sh, BOOL), a, b], sh, F16)


# ---- constants --------------------------------------------------------
w_arange = ini(np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1), np.float32)
pal16 = ini(np.arange(1, 11, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)
iota = ini(np.arange(M, dtype=np.int64), np.int64)          # (30,)
one_i = ini([1], np.int64); two_i = ini([2], np.int64)
zero_i = ini([0], np.int64); m1_i = ini([M - 1], np.int64); guard = ini([M], np.int64)
sh1 = ini([1], np.int64)
half = ini(np.float32(0.5), np.float32)
four16 = ini(np.float16(4.0), np.float16)
padc = ini([0, 0, 0, 0, 0, 0, 0, 1], np.int64)   # pad axis3 (cols) +1 on right
padr = ini([0, 0, 0, 0, 0, 0, 1, 0], np.int64)   # pad axis2 (rows) +1 bottom

# ---- value plane Vp: in-grid colour+1, in-grid bg=1, out-of-grid 0 ----
Vf = n("Conv", ["input", w_arange], (1, 1, M, M), F32)
Vp = n("Cast", [Vf], (1, 1, M, M), F16, to=F16)
ingrid_b = n("Greater", [Vf, half], (1, 1, M, M), BOOL)   # in-grid mask (bool, reused in Where)

# ---- anchor (colour 3 -> Vp==4) bbox top-left R0,C0 -------------------
isanc = n("Cast", [n("Equal", [Vp, four16], (1, 1, M, M), BOOL)], (1, 1, M, M), F16, to=F16)
c3col = n("ReduceMax", [isanc], (1, 1, 1, M), F16, axes=[2], keepdims=1)
c3row = n("ReduceMax", [isanc], (1, 1, M, 1), F16, axes=[3], keepdims=1)
C0 = n("Reshape", [n("ArgMax", [c3col], (1, 1, 1, 1), I64, axis=3, keepdims=1), sh1], (1,), I64)
R0 = n("Reshape", [n("ArgMax", [c3row], (1, 1, 1, 1), I64, axis=2, keepdims=1), sh1], (1,), I64)
# S = 2*lo + 1   (reflection sum index)
Sc = n("Add", [n("Mul", [C0, two_i], (1,), I64), one_i], (1,), I64)
Sr = n("Add", [n("Mul", [R0, two_i], (1,), I64), one_i], (1,), I64)

# ---- reflected indices, guarded to a zero pad lane (=M) ---------------
def refl_idx(S):
    idx = n("Sub", [S, iota], (M,), I64)                       # S - c
    good = n("And", [n("GreaterOrEqual", [idx, zero_i], (M,), BOOL),
                     n("LessOrEqual", [idx, m1_i], (M,), BOOL)], (M,), BOOL)
    return n("Where", [good, idx, n("Expand", [guard, ini([M], np.int64)], (M,), I64)],
             (M,), I64)


idxC = refl_idx(Sc)
idxR = refl_idx(Sr)

# ---- horizontal reflection (gather cols of padded Vp) ----------------
padVc = n("Pad", [Vp, padc], (1, 1, M, M + 1), F16)
reflC = n("Gather", [padVc, idxC], (1, 1, M, M), F16, axis=3)
A = mx(Vp, reflC, (1, 1, M, M))

# ---- vertical reflection (gather rows of padded A) -------------------
padAr = n("Pad", [A, padr], (1, 1, M + 1, M), F16)
reflR = n("Gather", [padAr, idxR], (1, 1, M, M), F16, axis=2)
outV = mx(A, reflR, (1, 1, M, M))

# ---- mask to in-grid (reuse bool, no f16 cast), re-one-hot -> output --
zero16 = ini(np.float16(0.0), np.float16)
outVig = n("Where", [ingrid_b, outV, zero16], (1, 1, M, M), F16)
n("Equal", [outVig, pal16], (1, 10, M, M), BOOL, out="output")

graph = H.make_graph(
    nodes, "task112",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, M, M))],
    [H.make_tensor_value_info("output", TP.BOOL, (1, 10, M, M))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task112_mirror.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g); Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task112_mirror.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task112.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task112_mirror.onnx"), t, run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

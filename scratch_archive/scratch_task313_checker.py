"""task313: checkerboard / striped pattern extension (numpy-verified
266/266). Input is a variable square grid (5..20) with a periodic
pattern seeded in the top-left and a bg fill elsewhere; output fills
the whole grid with the period-2-or-3 pattern.

Rule: pat[j]=input[0,j]; period p = 2 if pat[2]==pat[0] else 3;
out[r,c] = pat[(r%2 + c + 1) % p].

Golf vs banked (62782, 12 Mul + Where on full 30x30 planes): NO big
plane at all. pat one-hots come straight from input[:, :, 0, 0:3]
(Q[k,j]); period flag f2 = dot(Q[:,0],Q[:,2]); a constant (2,3,30)
slot-selector S is blended between the p=2 and p=3 versions by f2;
the in-grid square mask is separable (u_row[r]*u_col[c]) and folded
into the parity vector E and the color plane; two small einsums, the
last one ("pbr,pkc->bkrc") writes (1,10,30,30) straight to output for
free. All value tensors fp16; biggest intermediate is (2,10,30).
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
I64 = TP.INT64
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


# ---- constant slot selectors (2 parities, 3 slots, 30 cols) -----------
P2 = np.zeros((2, 3, M), np.float16)
P3 = np.zeros((2, 3, M), np.float16)
for par in range(2):
    for c in range(M):
        P2[par, (par + c + 1) % 2, c] = 1.0
        P3[par, (par + c + 1) % 3, c] = 1.0
Econ = np.zeros((2, 1, M), np.float16)        # parity row-vector
for par in range(2):
    for r in range(M):
        if r % 2 == par:
            Econ[par, 0, r] = 1.0

S_p3 = ini(P3, np.float16)
S_p2 = ini(P2, np.float16)
E_k = ini(Econ, np.float16)
half16 = ini(np.float16(0.5), np.float16)

# slice / reshape index constants
qst = ini([0, 0], np.int64)
qen = ini([1, 3], np.int64)
qax = ini([2, 3], np.int64)
c0s = ini([0], np.int64); c0e = ini([1], np.int64); cax1 = ini([1], np.int64)
c2s = ini([2], np.int64); c2e = ini([3], np.int64)
ax01 = ini([0, 1], np.int64)
sh_103 = ini([10, 3], np.int64)
sh_1130 = ini([1, 1, M], np.int64)

# ---- in-grid square mask, separated into row / col indicators ---------
u_row = n("ReduceMax", ["input"], (1, 1, M, 1), F32, axes=[1, 3], keepdims=1)
u_col = n("ReduceMax", ["input"], (1, 1, 1, M), F32, axes=[1, 2], keepdims=1)
u_row16 = n("Reshape", [n("Cast", [u_row], (1, 1, M, 1), F16, to=F16), sh_1130],
            (1, 1, M), F16)
u_col16 = n("Reshape", [n("Cast", [u_col], (1, 1, 1, M), F16, to=F16), sh_1130],
            (1, 1, M), F16)

# ---- pattern one-hots Q[k,j] = input[:, k, 0, 0:3] --------------------
Qsl = n("Slice", ["input", qst, qen, qax], (1, 10, 1, 3), F32)
Q = n("Reshape", [n("Cast", [Qsl], (1, 10, 1, 3), F16, to=F16), sh_103],
      (10, 3), F16)

# ---- period flag f2 = sum_k Q[k,0]*Q[k,2] (1 iff pat[2]==pat[0]) ------
Qc0 = n("Slice", [Q, c0s, c0e, cax1], (10, 1), F16)
Qc2 = n("Slice", [Q, c2s, c2e, cax1], (10, 1), F16)
f2 = n("ReduceSum", [n("Mul", [Qc0, Qc2], (10, 1), F16), ax01], (), F16,
       keepdims=0)
f2b = n("Greater", [f2, half16], (), TP.BOOL)

# ---- selector S = (period==2 ? S_p2 : S_p3); fold u_col in ------------
S = n("Where", [f2b, S_p2, S_p3], (2, 3, M), F16)
Sm = n("Mul", [S, u_col16], (2, 3, M), F16)

# ---- parity vector with u_row folded in ------------------------------
Eu = n("Mul", [E_k, u_row16], (2, 1, M), F16)

# ---- final 3-operand einsum writes (1,10,30,30) straight to output ---
# output[b,k,r,c] = sum_{p,j} Eu[p,b,r] Q[k,j] Sm[p,j,c]   (free)
# the (2,10,30) color plane stays as ORT scratch, never a graph tensor.
n("Einsum", [Eu, Q, Sm], (1, 10, M, M), F16, out="output",
  equation="pbr,kj,pjc->bkrc")

graph = H.make_graph(
    nodes, "task313",
    [H.make_tensor_value_info("input", TP.FLOAT, (1, 10, M, M))],
    [H.make_tensor_value_info("output", TP.FLOAT16, (1, 10, M, M))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task313_checker.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task313_checker.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task313.json"))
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
    r = scorer.evaluate(onnx.load("/tmp/ng/task313_checker.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params",
                                "memory")})


if __name__ == "__main__":
    main()

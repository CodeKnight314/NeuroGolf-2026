"""task345: FIXED 10x10, colors {0,2,5}, samesize. MISSING from canon (virgin). 264/266 examples.
Bottom-row 2s are seeds; each shoots a vertical bar UP its column; when the cell directly above the
bar is a 5 the bar L-turns RIGHT once (marks the right-neighbor same row, continues up in col+1). 5s
kept. RULE verified 264/264 in numpy. BOUNDS (measured over all 264): max 1 deflection per ray, max
4 seeds, never runs off the right edge -> CLOSED-FORM single-deflection build (the prior pass deferred
this thinking it needed a ~20-iter unroll; it does NOT).

Per seed column c0 with the LOWEST 5 at row R (R = max row index with a 5 in that column):
  - straight (no 5 in col): light col c0 every row.
  - deflect: light c0 for rows R+1..9 ; light c0+1 for rows 0..R+1 (corner doubling at R+1).
Unified: Reff = fiveInCol*(R+1) - 1  (straight -> Reff=-1 -> all rows; defl -> Reff=R -> rows>R).
  baseC[r,c]  = (r > Reff[c]) & seed[c]
  deflC[r,c]  = (r <= R[c]+1) & hasDefl[c]   ; then SHIFT one column right (matmul shiftM) -> col c+1
  lit2 = clip(baseC + deflShift). outval = 5*five + 2*lit2*(1-five). uint8 Pad-99 re-onehot.
Masks read straight from input one-hot channels 5 and 2 (no crop einsum / eye matrix)."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64, U8 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64, TP.UINT8
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64, U8: np.uint8}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs
P = [1, 1, 10, 10]; RV = [1, 1, 1, 10]; CV = [1, 1, 10, 1]

# ---- read channel-5 (deflectors) and channel-2 bottom row (seeds) from one-hot input ----
ini([5, 0, 0], I64, "s5"); ini([6, 10, 10], I64, "e5"); ini([1, 2, 3], I64, "ax123")
n("Slice", ["input", "s5", "e5", "ax123"], "five32", P, F32)
n("Cast", ["five32"], "fiveF", P, F16, to=F16)
ini([2, 9, 0], I64, "s2"); ini([3, 10, 10], I64, "e2")
n("Slice", ["input", "s2", "e2", "ax123"], "seed32", RV, F32)
n("Cast", ["seed32"], "seedF", RV, F16, to=F16)

# ---- consts ----
ini(np.arange(10).reshape(1, 1, 10, 1).astype(np.float16), F16, "rowIdx")
for nm, v in [("one", 1.0), ("half", 0.5), ("two", 2.0), ("five", 5.0)]:
    ini(np.float16(v), F16, nm)
# shift-right-one-column matrix: M[k,j]=1 iff j==k+1  (col j gets col j-1)
M = np.zeros((10, 10), np.float16)
for k in range(9): M[k, k + 1] = 1.0
ini(M, F16, "shiftM")

# ---- per-column R (lowest 5 row) and presence ----
n("ReduceMax", ["fiveF"], "fiveInCol", RV, F16, axes=[2], keepdims=1)
n("Mul", ["fiveF", "rowIdx"], "Rplane", P, F16)
n("ReduceMax", ["Rplane"], "R", RV, F16, axes=[2], keepdims=1)
n("Add", ["R", "one"], "Rp1", RV, F16)

# ---- base lighting on the seed column: rows > Reff, Reff = fiveInCol*(R+1) - 1 ----
n("Mul", ["fiveInCol", "Rp1"], "ficRp1", RV, F16)
n("Sub", ["ficRp1", "one"], "Reff", RV, F16)
n("Greater", ["rowIdx", "Reff"], "baseCb", P, BOOL)
n("Cast", ["baseCb"], "baseCf", P, F16, to=F16)
n("Mul", ["baseCf", "seedF"], "baseC", P, F16)

# ---- deflected lighting: rows <= R+1 on deflecting seed columns, shifted one col right ----
n("Mul", ["seedF", "fiveInCol"], "hasDefl", RV, F16)
n("LessOrEqual", ["rowIdx", "Rp1"], "deflb", P, BOOL)
n("Cast", ["deflb"], "deflf", P, F16, to=F16)
n("Mul", ["deflf", "hasDefl"], "deflMasked", P, F16)
n("Einsum", ["deflMasked", "shiftM"], "deflShift", P, F16, equation="nchk,kj->nchj")

# ---- union -> lit2 (clip to {0,1}) ----
n("Add", ["baseC", "deflShift"], "lit2raw", P, F16)
n("Greater", ["lit2raw", "half"], "lit2b", P, BOOL)
n("Cast", ["lit2b"], "lit2", P, F16, to=F16)

# ---- value plane: 5 where five, else 2 where lit ----
n("Sub", ["one", "fiveF"], "notfive", P, F16)
n("Mul", ["lit2", "two"], "lit2x2", P, F16)
n("Mul", ["lit2x2", "notfive"], "v2", P, F16)
n("Mul", ["fiveF", "five"], "v5", P, F16)
n("Add", ["v5", "v2"], "outval", P, F16)
n("Cast", ["outval"], "outU", P, U8, to=U8)

# ---- uint8 Pad-99 re-onehot (color 0 is real bg; off-grid 99 matches no channel) ----
ini(np.uint8(99), U8, "p99")
ini(np.arange(0, 10).reshape(1, 10, 1, 1).astype(np.uint8), U8, "pal10")
ini([0, 0, 0, 0, 0, 0, 20, 20], I64, "padTo30")
n("Pad", ["outU", "padTo30", "p99"], "padded", [1, 1, 30, 30], U8, mode="constant")
n("Equal", ["padded", "pal10"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t345", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task345_deflect.onnx"; onnx.save(m, path)

import onnxruntime as ort
task = json.load(open("neurogolf-2026/task345.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
ok = 0; bad = []
for i, e in enumerate(exs):
    bm = scorer.convert_to_numpy(e)
    if bm is None: continue
    out = sess.run(["output"], {"input": bm["input"]})[0]
    if np.array_equal((out > 0.0).astype(np.float32), bm["output"]): ok += 1
    elif len(bad) < 5: bad.append(i)
print(f"ORT exact: {ok}/{len(exs)}  first-bad {bad}")
r = scorer.evaluate(m, task, run_examples=True)
print("cost", r.get("cost"), "params", r.get("params"), "memory", r.get("memory"),
      "points", round(r.get("points", 0), 3), "ready", r.get("ready"))

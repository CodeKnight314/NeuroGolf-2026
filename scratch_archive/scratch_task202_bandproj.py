"""task202: VARIABLE size, same palette, in-place. Current 33080 (FALSE-DRY: 2 'dry' passes were
OpenRouter-402 infra failures; only a trivial golfsearch nudge 33116->33080 = effectively virgin).
RULE (numpy 267/267): the grid is parallel SOLID-color bands (horizontal OR vertical). Each band has
0-anomaly cells. Each anomaly projects a full 0-LINE across the band's thickness at the anomaly's
position along the band's length:
  - horizontal bands (each ROW monochromatic): anomaly at (r,c) -> fill column c for ALL rows of r's
    color-band.  out0(r,c)=0 iff column c has an anomaly in row r's band.
  - vertical bands: symmetric (project the anomaly's row across the band's columns).
CHEAP FORM (the win): out0_horiz = rowMask^T @ rowMask @ A  (A = anomaly mask = one-hot channel 0;
rowMask[k,r] = row r has nonzero color k, k=1..9). Two 2-operand einsums, no per-color planes, no Where
on the full one-hot. Vertical = the transpose chain. Select by orientation (rows-monochromatic?).
Output via value+1 plane * notProj + projMask, then uint8 re-onehot Equal(arange(1,11)) (off-grid=0)."""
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
P4 = [1, 1, 30, 30]; P3 = [1, 30, 30]

# ---- value+1 plane: Vp1 = sum_k (k+1)*input[k]  (in-grid color+1 in 1..10, off-grid 0) ----
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.float32), F32, "wVp1")
n("Conv", ["input", "wVp1"], "Vp1_32", P4, F32)
n("Cast", ["Vp1_32"], "Vp1", P4, F16, to=F16)
ini(np.float16(1.0), F16, "one"); ini(np.float16(0.5), F16, "half")
# anomaly A = (Vp1 == 1)  (in-grid color-0 cells; off-grid Vp1=0 != 1)
n("Equal", ["Vp1", "one"], "Ab", P4, BOOL)
ini([1, 30, 30], I64, "sh3")
n("Reshape", ["Ab", "sh3"], "Abr", P3, BOOL); n("Cast", ["Abr"], "Ar", P3, F16, to=F16)

# ---- rowMask / colMask (presence of color k per row / per col), nonzero channels 1..9 ----
n("ReduceMax", ["input"], "rowM32", [1, 10, 30], F32, axes=[3], keepdims=0)
n("Cast", ["rowM32"], "rowM", [1, 10, 30], F16, to=F16)
n("ReduceMax", ["input"], "colM32", [1, 10, 30], F32, axes=[2], keepdims=0)
n("Cast", ["colM32"], "colM", [1, 10, 30], F16, to=F16)
ini([0, 1, 0], I64, "s_c1"); ini([1, 10, 30], I64, "e_c1"); ini([0, 1, 2], I64, "ax_c")
n("Slice", ["rowM", "s_c1", "e_c1", "ax_c"], "rowNz", [1, 9, 30], F16)
n("Slice", ["colM", "s_c1", "e_c1", "ax_c"], "colNz", [1, 9, 30], F16)

# ---- orientation: horiz = max_r (sum_{k=1..9} rowNz[k,r]) <= 1 ----
ini([1], I64, "ax1")
n("ReduceSum", ["rowNz", "ax1"], "rcount", [1, 1, 30], F16, keepdims=1)
n("ReduceMax", ["rcount"], "maxrc", [1, 1, 1], F16, axes=[2], keepdims=1)
ini(np.float16(1.5), F16, "onehalf")
n("Less", ["maxrc", "onehalf"], "horizb", [1, 1, 1], BOOL); n("Cast", ["horizb"], "horizF", [1, 1, 1], F16, to=F16)
n("Sub", ["one", "horizF"], "nothoriz", [1, 1, 1], F16)
# fold orientation into the masks: zero the inactive orientation so we can ADD the two chains
n("Mul", ["rowNz", "horizF"], "rowNzS", [1, 9, 30], F16)
n("Mul", ["colNz", "nothoriz"], "colNzS", [1, 9, 30], F16)

# ---- horizontal projection: out0h = rowNzS^T @ (rowNzS @ Ar)  (=0 if vertical) ----
n("Einsum", ["rowNzS", "Ar"], "M1", [1, 9, 30], F16, equation="nkr,nrc->nkc")
n("Einsum", ["rowNzS", "M1"], "out0h", P3, F16, equation="nkr,nkc->nrc")
# ---- vertical projection: out0v = (Ar @ colNzS^T) @ colNzS  (=0 if horizontal) ----
n("Einsum", ["Ar", "colNzS"], "M2", [1, 30, 9], F16, equation="nrc,nkc->nrk")
n("Einsum", ["M2", "colNzS"], "out0v", P3, F16, equation="nrk,nkc->nrc")

# ---- combine (exactly one is nonzero) + threshold, back to (1,1,30,30) ----
n("Add", ["out0h", "out0v"], "out0", P3, F16)
n("Greater", ["out0", "half"], "projb", P3, BOOL)
ini([1, 1, 30, 30], I64, "sh4")
n("Reshape", ["projb", "sh4"], "projb4", P4, BOOL); n("Cast", ["projb4"], "projF", P4, F16, to=F16)
n("Sub", ["one", "projF"], "notProj", P4, F16)

# ---- output value: outVp1 = Vp1*notProj + projF  (projected/anomaly -> 1 => color 0) ----
n("Mul", ["Vp1", "notProj"], "kept", P4, F16)
n("Add", ["kept", "projF"], "outVp1", P4, F16)
n("Cast", ["outVp1"], "outU", P4, U8, to=U8)

# ---- re-onehot: channel k <=> value k+1 ; off-grid 0 matches none ----
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.uint8), U8, "pal1_10")
n("Equal", ["outU", "pal1_10"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t202", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task202_bandproj.onnx"; onnx.save(m, path)

import onnxruntime as ort
task = json.load(open("neurogolf-2026/task202.json"))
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

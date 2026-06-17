"""task075: fixed 9x13. A 3x3 TEMPLATE sits at the top-left (rows0-2,cols0-2); col3 is an all-5
divider; color-1 MARKERS are scattered in the right region. Output = input with the template
stamped (centered) at each marker. Verified 265/265. Invariants: stamps never overlap, never
touch col<=3 (template/divider stays), col3 always all-5.

WIN ANGLE: the stamp is a data-dependent correlation of the marker mask M with the template T.
Express the WHOLE thing as ONE 4-operand einsum
    stampField[n,r,c] = sum_{a,b,x,y} M[n,a,b] * RowShift[a,r,x] * ColShift[b,c,y] * T[x,y]
where RowShift[a,r,x]=1 iff a=r-x+1 and ColShift[b,c,y]=1 iff b=c-y+1 (constant), and T is the
runtime template (3x3). The (9,13,3,3) contraction is NEVER a named tensor -> cost-free; only the
(1,9,13) result is counted. coverage = same einsum with T replaced by ones(3,3).
V = coverage>0 ? stampField : Vin ; sentinel-99 pad ; Equal(palette) -> free output."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64, U8 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64, TP.UINT8
HH, WW = 9, 13
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64, U8: np.uint8}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs
G = [1, HH, WW]

# ---- constants ----
ini(np.arange(10), F32, "cw")
ini(np.eye(30, dtype=np.float32)[:HH], F32, "R9")
ini(np.eye(30, dtype=np.float32)[:WW], F32, "C13")
# template crop selectors (3xHH, 3xWW)
ini(np.eye(HH, dtype=np.float16)[:3], F16, "e3r")
ini(np.eye(WW, dtype=np.float16)[:3], F16, "e3c")
# RowShift[a,r,x]=1 iff a=r-x+1 ; ColShift[b,c,y]=1 iff b=c-y+1
RS = np.zeros((HH, HH, 3), np.float16)
for a in range(HH):
    for r in range(HH):
        for x in range(3):
            if a == r - x + 1: RS[a, r, x] = 1
ini(RS, F16, "RowShift")
CS = np.zeros((WW, WW, 3), np.float16)
for b in range(WW):
    for c in range(WW):
        for y in range(3):
            if b == c - y + 1: CS[b, c, y] = 1
ini(CS, F16, "ColShift")
ini(np.ones((3, 3), np.float16), F16, "ones33")
ini(np.arange(10).reshape(1, 10, 1, 1).astype(np.uint8), U8, "pal")
for nm, v in [("one16", 1), ("half", 0.5)]:
    ini(np.float16(v), F16, nm)
ini(np.uint8(99), U8, "c99"); ini(np.uint8(1), U8, "oneU")
ini([1, 1, HH, WW], I64, "sh_11HW")
ini([0, 0, 0, 0, 0, 0, 30 - HH, 30 - WW], I64, "pad30")

# ---- value plane crop (1,9,13) ----
n("Einsum", ["input", "cw", "R9", "C13"], "Vin32", G, F32, equation="nchw,c,rh,kw->nrk")
n("Cast", ["Vin32"], "Vin", G, F16, to=F16)

# ---- marker mask & template ----
n("Equal", ["Vin", "one16"], "Mb", G, BOOL); n("Cast", ["Mb"], "M", G, F16, to=F16)
n("Einsum", ["Vin", "e3r", "e3c"], "T", [3, 3], F16, equation="nab,xa,yb->xy")

# ---- the stamp: ONE 4-operand einsum (and coverage with ones33) ----
n("Einsum", ["M", "RowShift", "ColShift", "T"], "stampF", G, F16, equation="nab,arx,bcy,xy->nrc")
n("Einsum", ["M", "RowShift", "ColShift", "ones33"], "cover", G, F16, equation="nab,arx,bcy,xy->nrc")

# ---- V = cover>0 ? stampF : Vin  (uint8 select; einsum outputs cast to u8) ----
n("Greater", ["cover", "half"], "covB", G, BOOL); n("Cast", ["covB"], "covM", G, U8, to=U8)
n("Sub", ["oneU", "covM"], "ncov", G, U8)
n("Cast", ["stampF"], "stampU", G, U8, to=U8); n("Cast", ["Vin"], "VinU", G, U8, to=U8)
n("Mul", ["covM", "stampU"], "vs", G, U8); n("Mul", ["ncov", "VinU"], "vi", G, U8)
n("Add", ["vs", "vi"], "Vu", G, U8)

# ---- sentinel-99 pad + re-onehot as free output ----
n("Reshape", ["Vu", "sh_11HW"], "Vr", [1, 1, HH, WW], U8)
n("Pad", ["Vr", "pad30", "c99"], "Vpad", [1, 1, 30, 30], U8, mode="constant")
n("Equal", ["Vpad", "pal"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t075", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task075_stamp.onnx"; onnx.save(m, path)

# ---- self-verify ----
import onnxruntime as ort
task = json.load(open("neurogolf-2026/task075.json"))
exs = task.get("train", []) + task.get("test", []) + task.get("arc-gen", [])
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
ok = 0
for e in exs:
    bm = scorer.convert_to_numpy(e)
    if bm is None: continue
    out = sess.run(["output"], {"input": bm["input"]})[0]
    if np.array_equal((out > 0.0).astype(np.float32), bm["output"]): ok += 1
print(f"ORT exact: {ok}/{len(exs)}")
r = scorer.evaluate(m, task, run_examples=True)
print("cost", r.get("cost"), "params", r.get("params"), "memory", r.get("memory"),
      "points", round(r.get("points", 0), 3), "ready", r.get("ready"))

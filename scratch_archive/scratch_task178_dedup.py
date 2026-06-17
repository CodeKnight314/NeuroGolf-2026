"""task178: 2-D run-length dedup. Grid is EITHER all-rows-uniform (each row a constant color ->
output the unique consecutive ROW colors as an Mx1 column) OR all-cols-uniform (-> 1xM row).
Grids <=14x14, no color 0 (0 == off-grid). Verified 268/268 (tmp/mirror178.py).

WIN ANGLE (vs 3 prior dry passes that built fat 2-D IV planes): never build the 2-D grid plane.
Crop only col0=X[:,0] and row0=X[0,:] (two 1-D value vectors). The WRONG orientation dedups to a
single run, the right one to M>=2 -> pick orientation by run-count (flag = runsCol>runsRow). Dedup
the chosen 1-D pattern via ONE 14x14 selection matrix (yn = chosenPat @ S, S[i,j]=isStart[i]*(destIdx[i]==j)).
Place into row0 (cols_uniform) or col0 (rows_uniform) by two outer products. Re-onehot only as the
FREE final Equal->output, using a sentinel-99 pad so off-grid matches no channel."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64, U8 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64, TP.UINT8
N = 14
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64, U8: np.uint8}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs
V = [1, N]              # (1,N) pattern vector
Q = [1, 1, N, N]        # 4-D value plane
_uid = [0]
def uid(p): _uid[0] += 1; return f"{p}{_uid[0]}"

# ---- constants ----
ini(np.arange(10), F32, "cw")                            # color-value weights (f32 crop)
ini(np.eye(30, dtype=np.float32)[:N], F32, "E14")        # crop selector
sel0 = np.zeros(30, np.float32); sel0[0] = 1; ini(sel0, F32, "sel0")  # pick row0/col0
ShW = np.zeros((N, N), np.float32)                       # shift-right: shPat[j]=pat[j-1]
for i in range(N - 1): ShW[i, i + 1] = 1
ini(ShW, F16, "ShW")
e0c = np.zeros((1, 1, N, 1), np.uint8); e0c[0, 0, 0, 0] = 1; ini(e0c, U8, "e0col")  # (1,1,N,1)
e0r = np.zeros((1, 1, 1, N), np.uint8); e0r[0, 0, 0, 0] = 1; ini(e0r, U8, "e0row")  # (1,1,1,N)
ini(np.arange(N).reshape(1, N).astype(np.float16), F16, "arange14")
ini(np.arange(1, 11).reshape(1, 10, 1, 1).astype(np.uint8), U8, "pal1")  # channel c tests v+1
ini(np.uint8(0), U8, "zeroU"); ini(np.uint8(1), U8, "oneU")
for nm, v in [("one16", 1), ("half", 0.5)]:
    ini(np.float16(v), F16, nm)
ini([1], I64, "ax1")
ini(np.array(1, np.int64), I64, "cumax")                 # 0-d axis for CumSum
ini([N, 1], I64, "sh_N1"); ini([1, 1, 1, N], I64, "sh_111N"); ini([1, 1, N, 1], I64, "sh_11N1")
ini([1, 1, 1, 1], I64, "sh_1111")
ini([0, 0, 0, 0, 0, 0, 30 - N, 30 - N], I64, "pad30")

# ---- crop two 1-D value patterns (no 2-D plane) ----
n("Einsum", ["input", "cw", "E14", "sel0"], "colP32", V, F32, equation="nchw,c,ih,w->ni")  # X[:,0]
n("Einsum", ["input", "cw", "sel0", "E14"], "rowP32", V, F32, equation="nchw,c,h,jw->nj")  # X[0,:]
n("Cast", ["colP32"], "colPat", V, F16, to=F16)
n("Cast", ["rowP32"], "rowPat", V, F16, to=F16)

# ---- run-start detection (returns isStart, runs) ----
def starts(pat, tag):
    ing = n("Greater", [pat, "half"], uid("ingB" + tag), V, BOOL); ingF = n("Cast", [ing], uid("ing" + tag), V, F16, to=F16)
    sh = n("Einsum", [pat, "ShW"], uid("sh" + tag), V, F16, equation="ni,ij->nj")
    df = n("Sub", [pat, sh], uid("df" + tag), V, F16); da = n("Abs", [df], uid("da" + tag), V, F16)
    nq = n("Greater", [da, "half"], uid("nqB" + tag), V, BOOL); nqF = n("Cast", [nq], uid("nq" + tag), V, F16, to=F16)
    isS = n("Mul", [ingF, nqF], uid("isS" + tag), V, F16)
    runs = n("ReduceSum", [isS, "ax1"], uid("runs" + tag), [1, 1], F16, keepdims=1)
    return isS, runs
isSc, runsC = starts("colPat", "C")
isSr, runsR = starts("rowPat", "R")

# ---- orientation: flag=1 iff rows_uniform (colPat has more runs) ----
flB = n("Greater", [runsC, runsR], "flB", [1, 1], BOOL); fl = n("Cast", [flB], "fl", [1, 1], F16, to=F16)
nfl = n("Sub", ["one16", "fl"], "nfl", [1, 1], F16)
def vsel(a, b, out):  # out = fl*a + nfl*b   (1,N)
    t1 = n("Mul", [fl, a], uid("t"), V, F16); t2 = n("Mul", [nfl, b], uid("t"), V, F16)
    return n("Add", [t1, t2], out, V, F16)
vsel("colPat", "rowPat", "chPat")
vsel(isSc, isSr, "chS")

# ---- compaction via selection matrix ----
n("CumSum", ["chS", "cumax"], "cs", V, F16)
n("Sub", ["cs", "one16"], "destIdx", V, F16)
n("Reshape", ["destIdx", "sh_N1"], "destR", [N, 1], F16)
n("Equal", ["destR", "arange14"], "eqMB", [N, N], BOOL); n("Cast", ["eqMB"], "eqM", [N, N], F16, to=F16)
n("Reshape", ["chS", "sh_N1"], "chSR", [N, 1], F16)
n("Mul", ["eqM", "chSR"], "S", [N, N], F16)
n("Einsum", ["chPat", "S"], "yn2", V, F16, equation="ni,ij->nj")  # dedup'd values (1,N)

# ---- placement (uint8 broadcast outer products): row0 (cols_uniform) or col0 (rows_uniform) ----
n("Cast", ["yn2"], "ynU2", V, U8, to=U8)
n("Reshape", ["ynU2", "sh_111N"], "ynRow", [1, 1, 1, N], U8)
n("Reshape", ["ynU2", "sh_11N1"], "ynCol", [1, 1, N, 1], U8)
n("Mul", ["e0col", "ynRow"], "trow", Q, U8)                        # row0 = yn
n("Mul", ["ynCol", "e0row"], "tcol", Q, U8)                        # col0 = yn
n("Cast", ["flB"], "flU0", [1, 1], U8, to=U8); n("Reshape", ["flU0", "sh_1111"], "flU", [1, 1, 1, 1], U8)
n("Sub", ["oneU", "flU"], "nflU", [1, 1, 1, 1], U8)
n("Mul", ["flU", "tcol"], "ot1", Q, U8); n("Mul", ["nflU", "trow"], "ot2", Q, U8)
n("Add", ["ot1", "ot2"], "outval", Q, U8)                          # 0..9, off=0

# ---- uint8 value+1 tail: on-cells -> v+1, off-cells -> 0; pad 0; Equal(pal=v+1) -> free output ----
n("Greater", ["outval", "zeroU"], "onB", Q, BOOL); n("Cast", ["onB"], "onU", Q, U8, to=U8)
n("Add", ["outval", "onU"], "ovp1", Q, U8)                         # on -> v+1, off -> 0
n("Pad", ["ovp1", "pad30", "zeroU"], "padded", [1, 1, 30, 30], U8, mode="constant")
n("Equal", ["padded", "pal1"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t178", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task178_dedup.onnx"; onnx.save(m, path)

# ---- self-verify ----
import onnxruntime as ort
task = json.load(open("neurogolf-2026/task178.json"))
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

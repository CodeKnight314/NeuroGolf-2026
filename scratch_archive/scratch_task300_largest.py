"""task300: variable input (5-9 x 9-15) -> bbox of the LARGEST shape (by colored-cell count).
RULE (verified 267/267): count cells per color (1..9); the most-frequent color is the target;
output = the input's content inside that color's bounding box (all colors/background inside kept).
It's a REDUCTION (out<=4x3 << input), so we work in one-hot space and Pad the one-hot straight
to 'output' (free) -- no value plane / value-Pad.

Construction (one-hot):
- cnt = Einsum('nkij->nk') per-channel count; zero ch0 (m19); c* = ArgMax over channels.
- sel(10,) = onehot(c*); rowocc = Einsum('nkij,k->ni',input,sel), colocc 'nkij,k->nj' (channel+
  one-axis contracted, NO 30x30 plane). bbox r0=ArgMax(rowocc>0) [first set], r1=ReduceMax(iota*has),
  H=r1-r0+1; same for cols.
- selection matrices SR[a,i]=Equal(i,r0+a) masked by (a<H): SRm = SR * (a<H); SCm likewise.
- extract = Einsum('nkij,ai,bj->nkab',input,SRm,SCm) -> (1,10,K,K) one-hot already zeroed beyond the
  true bbox (so cells past H/W become all-zero = out-of-grid). Cast u8, Pad -> output.
maxK=6 (observed bbox max 4x3 over 267; masking handles any size <=6)."""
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

KR, KC = 6, 5
ini(np.array([0]+[1]*9, np.float32), F32, "m19")
ini(np.arange(10).astype(np.float32), F32, "chiota")          # (10,)
ini(np.arange(30).reshape(1,30).astype(np.float32), F32, "iota")
ini(np.float32(0.0), F32, "z32"); ini(np.float32(1.0), F32, "one32"); ini(np.float32(99.0), F32, "big99")
ini(np.arange(KR).reshape(KR,1).astype(np.float32), F32, "aoff")
ini(np.arange(KC).reshape(KC,1).astype(np.float32), F32, "boff")
ini([1], I64, "rsh1")
ini([0,0,0,0, 0,0,30-KR,30-KC], I64, "pad30")

# 1. per-channel count -> argmax color (ch0 excluded)
n("Einsum", ["input"], "cnt", [1,10], F32, equation="nkij->nk")
n("Mul", ["cnt","m19"], "cntm", [1,10], F32)
n("ArgMax", ["cntm"], "cstar", [1,1], I64, axis=1, keepdims=1)
n("Cast", ["cstar"], "cstarf", [1,1], F32, to=F32)
n("Reshape", ["cstarf","rsh1"], "cstar1", [1], F32)
n("Equal", ["chiota","cstar1"], "selb", [10], BOOL)
n("Cast", ["selb"], "sel", [10], F32, to=F32)

# 2. row/col occupancy of the target color
n("Einsum", ["input","sel"], "rowocc", [1,30], F32, equation="nkij,k->ni")
n("Einsum", ["input","sel"], "colocc", [1,30], F32, equation="nkij,k->nj")

def bbox(occ, tag):
    n("Greater", [occ,"z32"], f"{tag}has", [1,30], BOOL)
    n("Cast", [f"{tag}has"], f"{tag}hf", [1,30], F32, to=F32)
    n("ArgMax", [f"{tag}hf"], f"{tag}0i", [1,1], I64, axis=1, keepdims=1)   # first set = min
    n("Cast", [f"{tag}0i"], f"{tag}0", [1,1], F32, to=F32)
    n("Mul", ["iota", f"{tag}hf"], f"{tag}m", [1,30], F32)
    n("ReduceMax", [f"{tag}m"], f"{tag}1", [1,1], F32, axes=[1], keepdims=1) # last set = max idx
    n("Sub", [f"{tag}1", f"{tag}0"], f"{tag}d", [1,1], F32)
    n("Add", [f"{tag}d","one32"], f"{tag}len", [1,1], F32)                   # length = max-min+1
    return f"{tag}0", f"{tag}len"
r0, Hlen = bbox("rowocc", "r")
c0, Wlen = bbox("colocc", "c")

# 3. selection matrices; fold the (a>=len) mask into the offset (push out-of-range rows to +99 = no match)
def selector(r0, ln, off, K, tag):
    n("GreaterOrEqual", [off, ln], f"{tag}ge", [K,1], BOOL)
    n("Cast", [f"{tag}ge"], f"{tag}gef", [K,1], F32, to=F32)
    n("Mul", [f"{tag}gef","big99"], f"{tag}gb", [K,1], F32)
    n("Add", [off, r0], f"{tag}ra", [K,1], F32)
    n("Add", [f"{tag}ra", f"{tag}gb"], f"{tag}ra2", [K,1], F32)        # r0+a, or +99 when a>=len
    n("Equal", ["iota", f"{tag}ra2"], f"{tag}S", [K,30], BOOL)
    n("Cast", [f"{tag}S"], f"{tag}Sf", [K,30], F32, to=F32)
    return f"{tag}Sf"
SRm = selector(r0, Hlen, "aoff", KR, "R")
SCm = selector(c0, Wlen, "boff", KC, "C")

# 4. extract one-hot bbox window (already zeroed beyond true H/W) -> pad to output
n("Einsum", ["input",SRm,SCm], "extract", [1,10,KR,KC], F32, equation="nkij,ai,bj->nkab")
n("Cast", ["extract"], "ext8", [1,10,KR,KC], U8, to=U8)
n("Pad", ["ext8","pad30"], "output", [1,10,30,30], U8)

g = H.make_graph(nodes, "t300", [H.make_tensor_value_info("input", F32, [1,10,30,30])],
                 [H.make_tensor_value_info("output", U8, [1,10,30,30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task300_largest.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task300.json")); ex = d["train"]+d["test"]+d.get("arc-gen", [])
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
def oh(g):
    g = np.array(g); a = np.zeros((1,10,30,30), np.float32)
    for r in range(g.shape[0]):
        for c in range(g.shape[1]): a[0, g[r,c], r, c] = 1.0
    return a
ok=0; bad=[]
for i,e in enumerate(ex):
    out = sess.run(None, {"input": oh(e["input"])})[0][0] > 0.0
    exp = np.array(e["output"]); eh = np.zeros((10,30,30), bool)
    for r in range(exp.shape[0]):
        for c in range(exp.shape[1]): eh[exp[r,c], r, c] = True
    if np.array_equal(out, eh): ok += 1
    elif len(bad) < 5: bad.append(i)
print(f"ORT exact: {ok}/{len(ex)}  fails {bad}")
res = scorer.evaluate(m, d, run_examples=True)
print(f"cost={res['cost']} params={res['params']} memory={res['memory']} points={res['points']:.3f} ready={res['ready']}")

"""task102: FIXED 12x12, input {0,5}, output {0,2,5}. MISSING from canon (3 dry passes were OpenRouter
-402 FALSE dryness = effectively virgin). 267/267.
Hollow shapes of color 5; an ENCLOSED empty hole is filled with 2 IFF the hole is a solid SQUARE
(kxk, k in 1..4). Non-square rectangular holes (2x4, 4x3, 1x2) and L-shaped holes are NOT filled.

BUILD (scan-free, CC-free): ray-enclosure + a TWO-BOX-SUM exact-square detector.
- five = input ch5 (12x12). empty = 1 - five (palette only {0,5} in-grid). enc = empty & 5-in-all-4-dirs.
- For k=1..4 (anchored top-left at (r,c)):
    E_k  = boxsum(enc, k)      [Conv ones kxk, pad bottom-right]   == k^2  -> kxk block all enclosed
    S2_k = boxsum(enc, k+2)    [(k+2)x(k+2) around it]             == k^2  -> NO extra enc leaks past
                                                                              the kxk  => hole is EXACTLY kxk
    sq_k = (E_k==k^2)&(S2_k==k^2)   ;  fill_k = boxsum(sq_k, k, pad top-left) > 0  [spread to the block]
- fillAny = OR_k fill_k ; outval = 5*five + 2*fillAny ; uint8 Pad-99 re-onehot Equal(arange(0,10))."""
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
G = 12; P = [1, 1, G, G]

# ---- five / empty ----
ini([5, 0, 0], I64, "s5"); ini([6, G, G], I64, "e5"); ini([1, 2, 3], I64, "ax123")
n("Slice", ["input", "s5", "e5", "ax123"], "five32", P, F32)
n("Cast", ["five32"], "five", P, F16, to=F16)
ini(np.float16(1.0), F16, "one")
n("Sub", ["one", "five"], "empty", P, F16)

# ---- per-k exact-square detection + fill ----
# (no separate enclosure needed: palette is {0,5}, so S2(empty)==k^2 forces the full (k+2)-ring of 5s.)
ini(np.float16(0.0), F16, "zero")
fills = []
for k in (1, 2, 3, 4):
    kk = float(k * k)
    ini(np.ones((1, 1, k, k), np.float16), F16, f"ok{k}")
    ini(np.ones((1, 1, k + 2, k + 2), np.float16), F16, f"ok2{k}")
    ini(np.float16(kk), F16, f"kk{k}")
    n("Conv", ["empty", f"ok{k}"], f"E{k}", P, F16, pads=[0, 0, k - 1, k - 1])
    n("Conv", ["empty", f"ok2{k}"], f"S2{k}", P, F16, pads=[1, 1, k, k])
    n("Equal", [f"E{k}", f"kk{k}"], f"eqE{k}", P, BOOL)
    n("Equal", [f"S2{k}", f"kk{k}"], f"eqS{k}", P, BOOL)
    n("And", [f"eqE{k}", f"eqS{k}"], f"sqb{k}", P, BOOL)
    n("Cast", [f"sqb{k}"], f"sq{k}", P, F16, to=F16)
    n("Conv", [f"sq{k}", f"ok{k}"], f"fillc{k}", P, F16, pads=[k - 1, k - 1, 0, 0])
    fills.append(f"fillc{k}")

n("Sum", fills, "fillSum", P, F16)
n("Greater", ["fillSum", "zero"], "fillb", P, BOOL)
n("Cast", ["fillb"], "fillf", P, F16, to=F16)

# ---- value plane: 5 where five, 2 where filled ----
ini(np.float16(2.0), F16, "two"); ini(np.float16(5.0), F16, "fivev")
n("Mul", ["fillf", "two"], "v2", P, F16)
n("Mul", ["five", "fivev"], "v5", P, F16)
n("Add", ["v5", "v2"], "outval", P, F16)
n("Cast", ["outval"], "outU", P, U8, to=U8)

# ---- uint8 Pad-99 re-onehot ----
ini(np.uint8(99), U8, "p99")
ini(np.arange(0, 10).reshape(1, 10, 1, 1).astype(np.uint8), U8, "pal10")
ini([0, 0, 0, 0, 0, 0, 30 - G, 30 - G], I64, "padTo30")
n("Pad", ["outU", "padTo30", "p99"], "padded", [1, 1, 30, 30], U8, mode="constant")
n("Equal", ["padded", "pal10"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t102", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True)
path = "/tmp/ng/task102_squarefill.onnx"; onnx.save(m, path)

import onnxruntime as ort
task = json.load(open("neurogolf-2026/task102.json"))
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

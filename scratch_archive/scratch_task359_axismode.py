"""task359: input is colour-banded (vertical OR horizontal bands) corrupted with
sprinkled noise; output denoises so every line becomes its majority colour.
Per-AXIS MODE denoise: input is already one-hot, so ReduceSum over a spatial axis
gives per-line colour counts; ArgMax picks the majority; orientation chosen by
comparing total row-coherence vs col-coherence. Variable size up to 15x15.
See notes/task359.md."""
import numpy as np, onnx, json, sys, os
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
sys.path.insert(0, "lab"); import scorer
F16, F32, BOOL, I64 = TP.FLOAT16, TP.FLOAT, TP.BOOL, TP.INT64
inits, nodes, vinfo = [], [], []
_NP = {F16: np.float16, F32: np.float32, BOOL: np.bool_, I64: np.int64}
def ini(arr, dt, name):
    inits.append(NH.from_array(np.asarray(arr, dtype=_NP[dt]), name)); return name
def n(op, ins, outs, shape, tp, **attrs):
    nodes.append(H.make_node(op, ins, [outs], **attrs))
    if outs != "output": vinfo.append(H.make_tensor_value_info(outs, tp, shape))
    return outs

ini(np.arange(0, 10).reshape(1, 10, 1, 1), F16, "pal")
ini(np.float16(-1.0), F16, "neg1"); ini(np.float32(0.5), F32, "half32")
ini([2], I64, "ax2"); ini([3], I64, "ax3"); ini([1], I64, "ax1")
ini([0, 1, 2, 3], I64, "axAll")

# per-line colour counts (input is one-hot, so a ReduceSum over a spatial axis counts)
n("ReduceSum", ["input", "ax2"], "cc", [1, 10, 1, 30], F32, keepdims=1)   # per-col
n("ReduceSum", ["input", "ax3"], "cr", [1, 10, 30, 1], F32, keepdims=1)   # per-row

# majority colour per line (ArgMax over colour axis; lowest index on tie)
n("ArgMax", ["cc"], "ccc", [1, 1, 1, 30], I64, axis=1, keepdims=1)
n("ArgMax", ["cr"], "crc", [1, 1, 30, 1], I64, axis=1, keepdims=1)
n("Cast", ["ccc"], "cccf", [1, 1, 1, 30], F16, to=F16)
n("Cast", ["crc"], "crcf", [1, 1, 30, 1], F16, to=F16)

# orientation: total per-line max-count (coherence). row-banded iff rowscore > colscore
n("ReduceMax", ["cc"], "ccm", [1, 1, 1, 30], F32, axes=[1], keepdims=1)
n("ReduceMax", ["cr"], "crm", [1, 1, 30, 1], F32, axes=[1], keepdims=1)
n("ReduceSum", ["ccm", "axAll"], "colscore", [1, 1, 1, 1], F32, keepdims=1)
n("ReduceSum", ["crm", "axAll"], "rowscore", [1, 1, 1, 1], F32, keepdims=1)
n("Greater", ["rowscore", "colscore"], "selrow", [1, 1, 1, 1], BOOL)

# selected mode colour per cell (Where broadcasts (1,1,30,1) & (1,1,1,30) -> (1,1,30,30))
n("Where", ["selrow", "crcf", "cccf"], "selc", [1, 1, 30, 30], F16)

# in-grid mask from per-axis fill counts (avoids any 30x30 f32 plane)
n("ReduceSum", ["cr", "ax1"], "rowfill", [1, 1, 30, 1], F32, keepdims=1)
n("ReduceSum", ["cc", "ax1"], "colfill", [1, 1, 1, 30], F32, keepdims=1)
n("Greater", ["rowfill", "half32"], "rowfb", [1, 1, 30, 1], BOOL)
n("Greater", ["colfill", "half32"], "colfb", [1, 1, 1, 30], BOOL)
n("And", ["rowfb", "colfb"], "ingrid", [1, 1, 30, 30], BOOL)

# out-of-grid -> sentinel -1 (matches no palette colour); re-one-hot to output
n("Where", ["ingrid", "selc", "neg1"], "selm", [1, 1, 30, 30], F16)
n("Equal", ["selm", "pal"], "output", [1, 10, 30, 30], BOOL)

g = H.make_graph(nodes, "t359", [H.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
                 [H.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])], inits, value_info=vinfo)
m = H.make_model(g, opset_imports=[H.make_opsetid("", 14)], ir_version=7)
onnx.checker.check_model(m)
os.makedirs("/tmp/ng", exist_ok=True); path = "/tmp/ng/task359_axismode.onnx"; onnx.save(m, path)

import onnxruntime as ort
d = json.load(open("neurogolf-2026/task359.json")); ex = d["train"] + d["test"] + d.get("arc-gen", [])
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
print(f"cost={res['cost']} points={res['points']:.3f} ready={res['ready']}")

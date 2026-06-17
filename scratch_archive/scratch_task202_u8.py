"""task202 u8-tail golf (was 31247): band anomaly-projection. Same quadratic-form
construction as the current best (Mask^T @ Mask @ A via 2-operand einsums, orientation
folded into the masks), but the VALUE/PROJECTION/OUTPUT TAIL is cast to uint8 instead
of f16. Those planes carry only small integers — value plane in {0..10}, projection
mask in {0,1} — so u8 is byte-exact, and every op in the tail (Equal/Mul/Sub/Add/Cast)
has a u8 kernel in ORT 1.23.2.

The einsum chain MUST stay f16 (no u8 MatMul/Einsum kernel) and the input-coupling f32
planes (Conv value plane, ReduceMax band masks) are forced f32. The win is purely the
tail: Vp1 1800->900, projF->projU 1800->900, notProj 1800->900, kept 1800->900,
outVp1 1800->900, and the separate outU cast (900) is eliminated (outVp1 is already u8).

Prior note wrongly concluded "floors ~31K" — it kept the tail in f16. Rule unchanged
(numpy 267/267): parallel solid-color bands; each color-0 anomaly projects a 0-line
across its band's thickness.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

F32 = TensorProto.FLOAT
F16 = TensorProto.FLOAT16
U8 = TensorProto.UINT8
I64 = TensorProto.INT64
BOOL = TensorProto.BOOL


class B:
    def __init__(self):
        self.nodes, self.inits, self.vinfo = [], [], []
        self.k = 0

    def ini(self, name, arr, tp):
        arr = np.asarray(arr)
        self.inits.append(helper.make_tensor(name, tp, arr.shape,
                                             arr.flatten().tolist()))
        return name

    def n(self, op, ins, out, shape, tp, **attrs):
        self.nodes.append(helper.make_node(op, ins, [out], **attrs))
        if out != "output":
            self.vinfo.append(helper.make_tensor_value_info(out, tp, shape))
        return out


def build():
    b = B()
    # ---- constants ----
    b.ini("wVp1", np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1), F32)
    b.ini("pal", np.arange(1, 11, dtype=np.uint8).reshape(1, 10, 1, 1), U8)
    b.ini("oneU", np.uint8(1), U8)          # u8 scalar for tail
    b.ini("oneF", np.float16(1.0), F16)     # f16 scalar for orientation fold
    b.ini("half", np.float16(0.5), F16)
    b.ini("onehalf", np.float16(1.5), F16)
    b.ini("sh3", [1, 30, 30], I64)
    b.ini("sh4", [1, 1, 30, 30], I64)
    b.ini("s_c1", [0, 1, 0], I64)
    b.ini("e_c1", [1, 10, 30], I64)
    b.ini("ax_c", [0, 1, 2], I64)
    b.ini("ax1", [1], I64)

    # ---- value plane (f32 conv -> u8) ----
    b.n("Conv", ["input", "wVp1"], "Vp1_32", [1, 1, 30, 30], F32)
    b.n("Cast", ["Vp1_32"], "Vp1", [1, 1, 30, 30], U8, to=U8)        # u8 value
    # ---- anomaly mask (value==1 == color 0) -> f16 for einsum ----
    b.n("Equal", ["Vp1", "oneU"], "Ab", [1, 1, 30, 30], BOOL)
    b.n("Reshape", ["Ab", "sh3"], "Abr", [1, 30, 30], BOOL)
    b.n("Cast", ["Abr"], "Ar", [1, 30, 30], F16, to=F16)
    # ---- band masks (f32 reducemax -> f16 for einsum) ----
    b.n("ReduceMax", ["input"], "rowM32", [1, 10, 30], F32, axes=[3], keepdims=0)
    b.n("Cast", ["rowM32"], "rowM", [1, 10, 30], F16, to=F16)
    b.n("ReduceMax", ["input"], "colM32", [1, 10, 30], F32, axes=[2], keepdims=0)
    b.n("Cast", ["colM32"], "colM", [1, 10, 30], F16, to=F16)
    b.n("Slice", ["rowM", "s_c1", "e_c1", "ax_c"], "rowNz", [1, 9, 30], F16)
    b.n("Slice", ["colM", "s_c1", "e_c1", "ax_c"], "colNz", [1, 9, 30], F16)
    # ---- orientation: rows monochromatic? ----
    b.n("ReduceSum", ["rowNz", "ax1"], "rcount", [1, 1, 30], F16, keepdims=1)
    b.n("ReduceMax", ["rcount"], "maxrc", [1, 1, 1], F16, axes=[2], keepdims=1)
    b.n("Less", ["maxrc", "onehalf"], "horizb", [1, 1, 1], BOOL)
    b.n("Cast", ["horizb"], "horizF", [1, 1, 1], F16, to=F16)
    b.n("Sub", ["oneF", "horizF"], "nothoriz", [1, 1, 1], F16)
    b.n("Mul", ["rowNz", "horizF"], "rowNzS", [1, 9, 30], F16)
    b.n("Mul", ["colNz", "nothoriz"], "colNzS", [1, 9, 30], F16)
    # ---- quadratic-form projection (f16 einsums) ----
    b.n("Einsum", ["rowNzS", "Ar"], "M1", [1, 9, 30], F16, equation="nkr,nrc->nkc")
    b.n("Einsum", ["rowNzS", "M1"], "out0h", [1, 30, 30], F16, equation="nkr,nkc->nrc")
    b.n("Einsum", ["Ar", "colNzS"], "M2", [1, 30, 9], F16, equation="nrc,nkc->nrk")
    b.n("Einsum", ["M2", "colNzS"], "out0v", [1, 30, 30], F16, equation="nrk,nkc->nrc")
    b.n("Add", ["out0h", "out0v"], "out0", [1, 30, 30], F16)
    b.n("Greater", ["out0", "half"], "projb", [1, 30, 30], BOOL)
    b.n("Reshape", ["projb", "sh4"], "projb4", [1, 1, 30, 30], BOOL)
    # ---- output tail: ALL u8 ----
    b.n("Cast", ["projb4"], "projU", [1, 1, 30, 30], U8, to=U8)
    b.n("Sub", ["oneU", "projU"], "notProj", [1, 1, 30, 30], U8)
    b.n("Mul", ["Vp1", "notProj"], "kept", [1, 1, 30, 30], U8)
    b.n("Add", ["kept", "projU"], "outVp1", [1, 1, 30, 30], U8)
    b.n("Equal", ["outVp1", "pal"], "output", [1, 10, 30, 30], BOOL)

    graph = helper.make_graph(
        b.nodes, "task202_u8",
        [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])],
        initializer=b.inits, value_info=b.vinfo)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 7
    return model


def onehot(g):
    g = np.asarray(g)
    H, W = g.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(min(H, 30)):
        for c in range(min(W, 30)):
            x[0, g[r, c], r, c] = 1.0
    return x


def main():
    m = build()
    onnx.checker.check_model(m)
    onnx.save(m, "/tmp/ng/task202_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task202_u8.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task202.json"))
    exs = t["train"] + t["test"] + t.get("arc-gen", [])
    bad = ev = 0
    for k, ex in enumerate(exs):
        gi = np.asarray(ex["input"]); go = np.asarray(ex["output"])
        if max(gi.shape) > 30 or max(go.shape) > 30:
            continue  # unrepresentable (grader skips too)
        ev += 1
        y = sess.run(None, {"input": onehot(gi)})[0]
        if not np.array_equal(y > 0, onehot(go) > 0):
            bad += 1
            if bad <= 3:
                print("MISMATCH ex", k, "shape", gi.shape)
    print(f"onnxruntime exact: {ev - bad}/{ev} evaluable ({len(exs)} total)")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory")
           if k in r})


if __name__ == "__main__":
    main()

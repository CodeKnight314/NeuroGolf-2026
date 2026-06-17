"""task061 u8 value-plane collapse (was 17928): periodic colour sequence.

Original (opset 10, work/best/task061.onnx): presence=ReduceMax(input) -> pres_idx=*idx
-> P=ReduceMax = max present colour index; valmod = Mod(rc, P) = cycle position per cell
(rc = a fixed 18x18 position ramp); eq = Equal(valmod, km1[k]=k-1) = one-hot; eqf =
Cast(eq, f32) [1,10,18,18] = 12960B (!!) only so opset-10 Pad (no bool kernel) could pad it.

Two collapses:
1. The f32 cast is pure waste — opset-14 Pad takes bool. (would already be ~4968, +1.28)
2. Go further: keep a single u8 VALUE plane = valmod, Pad it with a SENTINEL (200, matches
   no palette entry), then Equal(vpad_u8, km1_u8) -> output directly. The pre-pad one-hot
   (eq bool 3240) and the f32 cast (12960) both vanish; only valmod i32 1296 + valmod_u8 324
   + vpad_u8 [1,1,30,30] 900 remain. km1 = [-1,0..8]; -1 -> 255 in u8 and valmod in [0,9]
   never hits 255, so channel 0 stays always-off exactly as before. Sentinel 200 != {255,0..8}
   so out-of-grid pads to all-false. Byte-identical to the verified f32 net.

Mod stays i32 (cast valmod->u8 AFTER); ORT has u8 Cast/Pad/Equal kernels. rc is loaded from
the original model so the position ramp is byte-exact.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper as nh

F32 = TensorProto.FLOAT
I32 = TensorProto.INT32
U8 = TensorProto.UINT8
I64 = TensorProto.INT64
BOOL = TensorProto.BOOL

SENT = 200  # pad sentinel: not in {255 (=-1), 0..8}


def build():
    nodes, inits, vinfo = [], [], []

    def ini(name, arr, tp):
        arr = np.asarray(arr)
        inits.append(helper.make_tensor(name, tp, arr.shape, arr.flatten().tolist()))
        return name

    def n(op, ins, out, shape, tp, **attrs):
        nodes.append(helper.make_node(op, ins, [out], **attrs))
        if out != "output":
            vinfo.append(helper.make_tensor_value_info(out, tp, shape))
        return out

    # rc (position ramp) copied byte-exact from the original model
    orig = onnx.load("work/best/task061.onnx")
    rc = {i.name: nh.to_array(i) for i in orig.graph.initializer}["rc"]
    ini("rc", rc.astype(np.int32), I32)
    ini("idx", np.arange(0, 10, dtype=np.float32).reshape(1, 10, 1, 1), F32)
    ini("km1", np.array([255, 0, 1, 2, 3, 4, 5, 6, 7, 8], np.uint8).reshape(1, 10, 1, 1), U8)
    ini("pads", [0, 0, 0, 0, 0, 0, 12, 12], I64)
    ini("sent", np.uint8(SENT), U8)

    # ---- period detection (tiny f32) ----
    n("ReduceMax", ["input"], "presence", [1, 10, 1, 1], F32, axes=[2, 3], keepdims=1)
    n("Mul", ["presence", "idx"], "pres_idx", [1, 10, 1, 1], F32)
    n("ReduceMax", ["pres_idx"], "Pf", [1, 1, 1, 1], F32, axes=[1], keepdims=1)
    n("Cast", ["Pf"], "Pi", [1, 1, 1, 1], I32, to=I32)
    # ---- cycle position, collapse to u8 value plane ----
    n("Mod", ["rc", "Pi"], "valmod", [1, 1, 18, 18], I32)
    n("Cast", ["valmod"], "vu8", [1, 1, 18, 18], U8, to=U8)
    n("Pad", ["vu8", "pads", "sent"], "vpad", [1, 1, 30, 30], U8, mode="constant")
    n("Equal", ["vpad", "km1"], "output", [1, 10, 30, 30], BOOL)

    graph = helper.make_graph(
        nodes, "task061_u8",
        [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])],
        initializer=inits, value_info=vinfo)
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
    onnx.save(m, "/tmp/ng/task061_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task061_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task061.json"))
    exs = t["train"] + t["test"] + t.get("arc-gen", [])
    bad = ev = 0
    for k, ex in enumerate(exs):
        gi = np.asarray(ex["input"]); go = np.asarray(ex["output"])
        if max(gi.shape) > 30 or max(go.shape) > 30:
            continue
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
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory") if k in r})


if __name__ == "__main__":
    main()

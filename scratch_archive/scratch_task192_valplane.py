"""task192: fill solid rectangles, recolor kept region to the dominant
non-bg color M, remove noise.  Semantics = the banked 51968 net exactly
(2x2 all-nonzero block detect -> ConvTranspose dilate = keep; ArgMax of
per-color counts = M; paint kept cells M, in-grid-else background).

GOLF: the banked net materialized fg9 (1,9,30,30 f16 =16200B) + out_h
(1,10,30,30 f16 =18000B) = 34200B to assemble the one-hot.  Collapse to a
SINGLE (1,1,30,30) f16 VALUE PLANE: VP = M where kept, 0 in-grid-bg, 99
out-of-grid; then Equal(VP, palette 0..9) straight into "output" (free).
Also drop the keep f16 cast (use keep_b bool directly in float Where).
51968 -> ~16.9K (+~1.12).
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as TP

F16 = TP.FLOAT16
F32 = TP.FLOAT
BOOL = TP.BOOL
I64 = TP.INT64
nodes, inits, vinfo = [], [], []
cnt_ = 0


def ini(arr, dtype=np.float32, name=None):
    global cnt_
    nm = name or f"i{cnt_}"
    cnt_ += 1
    inits.append(onnx.numpy_helper.from_array(np.asarray(arr, dtype), nm))
    return nm


def n(op, ins, shape, tp=F32, out=None, **attrs):
    global cnt_
    nm = out or f"t{cnt_}"
    cnt_ += 1
    nodes.append(H.make_node(op, ins, [nm], **attrs))
    if nm != "output":
        vinfo.append(H.make_tensor_value_info(nm, tp, shape))
    return nm


# ---- constants ----
k2_nz = np.zeros((1, 10, 2, 2), np.float32)
k2_nz[0, 1:, :, :] = 1.0                      # count non-bg cells in 2x2
k2nzW = ini(k2_nz, np.float32)
k2hW = ini(np.ones((1, 1, 2, 2), np.float16), np.float16)
palette = ini(np.arange(0, 10, dtype=np.float16).reshape(1, 10, 1, 1), np.float16)
ax_ch = ini([1], np.int64)
ax_hw = ini([2, 3], np.int64)
s_c1 = ini([0, 1, 0, 0], np.int64)
e_c10 = ini([1, 10, 1, 1], np.int64)
ax_all = ini([0, 1, 2, 3], np.int64)
thr35 = ini(np.float32(3.5), np.float32)
half16 = ini(np.float16(0.5), np.float16)
half32 = ini(np.float32(0.5), np.float32)
one16 = ini(np.float16(1.0), np.float16)
zero16 = ini(np.float16(0.0), np.float16)
c99 = ini(np.float16(99.0), np.float16)

# ---- detection (on f32 input; these planes are forced f32) ----
in_grid = n("ReduceSum", ["input", ax_ch], (1, 1, 30, 30), F32, keepdims=1)
in_grid_b = n("Greater", [in_grid, half32], (1, 1, 30, 30), BOOL)
sq_count = n("Conv", ["input", k2nzW], (1, 1, 29, 29), F32)
sq_good_b = n("Greater", [sq_count, thr35], (1, 1, 29, 29), BOOL)
sq_good = n("Cast", [sq_good_b], (1, 1, 29, 29), F16, to=F16)
part = n("ConvTranspose", [sq_good, k2hW], (1, 1, 30, 30), F16)
keep_b = n("Greater", [part, half16], (1, 1, 30, 30), BOOL)

# ---- dominant non-bg color M = arg9 + 1 ----
counts = n("ReduceSum", ["input", ax_hw], (1, 10, 1, 1), F32, keepdims=1)
counts9 = n("Slice", [counts, s_c1, e_c10, ax_all], (1, 9, 1, 1), F32)
arg9 = n("ArgMax", [counts9], (1, 1, 1, 1), I64, axis=1, keepdims=1)
arg9f = n("Cast", [arg9], (1, 1, 1, 1), F16, to=F16)
M = n("Add", [arg9f, one16], (1, 1, 1, 1), F16)

# ---- value plane: kept->M, in-grid-bg->0, out-of-grid->99 ----
bgval = n("Where", [in_grid_b, zero16, c99], (1, 1, 30, 30), F16)
VP = n("Where", [keep_b, M, bgval], (1, 1, 30, 30), F16)
n("Equal", [VP, palette], (1, 10, 30, 30), BOOL, out="output")

graph = H.make_graph(
    nodes, "task192",
    [H.make_tensor_value_info("input", F32, (1, 10, 30, 30))],
    [H.make_tensor_value_info("output", BOOL, (1, 10, 30, 30))],
    inits, value_info=vinfo)
model = H.make_model(graph, opset_imports=[H.make_opsetid("", 14)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, "/tmp/ng/task192_valplane.onnx")


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(g)
    Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task192_valplane.onnx",
                                providers=["CPUExecutionProvider"])
    bsess = ort.InferenceSession("work/best/task192.onnx",
                                 providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task192.json"))
    bad = tot = mismatch_banked = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            xin = onehot(ex["input"])
            out = sess.run(None, {"input": xin})[0]
            exp = onehot(ex["output"])
            if not (out.astype(np.float32) > 0.0).astype(np.float32).__eq__(exp).all():
                bad += 1
                if bad <= 5:
                    print("MISMATCH vs expected", sp, kk)
            bout = (bsess.run(None, {"input": xin})[0].astype(np.float32) > 0.0)
            if not ((out.astype(np.float32) > 0.0) == bout).all():
                mismatch_banked += 1
    print(f"exact vs expected {tot-bad}/{tot};  differs from banked on {mismatch_banked}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task192_valplane.onnx"), t,
                        run_examples=True)
    print({kk: r[kk] for kk in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()

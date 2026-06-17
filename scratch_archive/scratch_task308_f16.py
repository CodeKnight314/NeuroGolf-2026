"""task308 f16/u8 dtype golf (was 21799). Rect/diamond symmetric-marker overlay.

The banked net (opset 17, 59 nodes) is kept VERBATIM in construction — same ReduceMin/
ReduceMax bbox, same rect-vs-diamond top-row-count test, same pattern Equals/And/Or. Only
dtypes change (every value here is a small integer or half-integer, f16/u8-exact):

  * COUNT branch stays f32 (the three ReduceSum(input) outputs are input-coupling f32;
    casting input would add an [1,10,30,30] plane). row_count / top_row_count_img /
    top_row_count stay f32.
  * COORDINATE + PATTERN branch -> f16. It starts from coordinate consts (ROW30/COL30/
    ROW7/COL7) selected by BOOL masks (row_has_b etc. are Greater outputs, dtype-free),
    so making the consts f16 makes the whole branch f16 without touching the count branch.
    Coords 0..29 and radii (rh/2, half-integers) are f16-exact; BIG=99/NEG=-99 fit f16.
  * MARK plane -> u8: mark_f = Cast(mark_b, u8); any_mark via u8 ReduceMax (ORT-OK).
  * col_count RESTRUCTURED away: col_has_b = And(Greater(col_count_all,0), not_bg) — drops
    the [1,10,1,30] f32 col_count (saved 900). row_count is kept (top_row_count needs it).
  * out7 Cast(bool->f32) DROPPED: opset-14 Pad takes bool directly (the cast only existed
    for opset-10 Pad). output = Pad(out7_b bool, pads, False).

Byte-identical to the verified baseline (dtype/output-path only). est cost ~14716 (+0.39).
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

    # ---- constants ----
    ini("color_ids", np.arange(10, dtype=np.int64).reshape(1, 10, 1, 1), I64)
    ini("axes_hw", [2, 3], I64)
    ini("axes_col", [3], I64)
    ini("axes_row", [2], I64)
    ini("pads_to_30", [0, 0, 0, 0, 0, 0, 23, 23], I64)
    ini("ZERO32", np.float32(0.0), F32)
    ini("ONE5_32", np.float32(1.5), F32)        # rect/diamond test (count branch, f32)
    ini("ZERO16", np.float16(0.0), F16)
    ini("HALF", np.float16(0.5), F16)
    ini("BIG", np.float16(99.0), F16)
    ini("NEG", np.float16(-99.0), F16)
    ini("ZEROu8", np.uint8(0), U8)
    ini("FALSE", np.array(False), BOOL)         # bool pad value
    ini("ROW30", np.arange(30, dtype=np.float16).reshape(1, 1, 30, 1), F16)
    ini("COL30", np.arange(30, dtype=np.float16).reshape(1, 1, 1, 30), F16)
    ini("ROW7", np.arange(7, dtype=np.float16).reshape(1, 1, 7, 1), F16)
    ini("COL7", np.arange(7, dtype=np.float16).reshape(1, 1, 1, 7), F16)

    # ---- background channel (f32, input-coupling) ----
    n("ReduceSum", ["input", "axes_hw"], "chan_count", [1, 10, 1, 1], F32, keepdims=1)
    n("ArgMax", ["chan_count"], "bg_i64", [1, 1, 1, 1], I64, axis=1, keepdims=1)
    n("Equal", ["color_ids", "bg_i64"], "bg_ch_b", [1, 10, 1, 1], BOOL)
    n("Not", ["bg_ch_b"], "not_bg_ch_b", [1, 10, 1, 1], BOOL)

    # ---- per-channel row/col occupancy (f32 input-coupling) ----
    n("ReduceSum", ["input", "axes_col"], "row_count_all", [1, 10, 30, 1], F32, keepdims=1)
    n("Where", ["not_bg_ch_b", "row_count_all", "ZERO32"], "row_count", [1, 10, 30, 1], F32)
    n("ReduceSum", ["input", "axes_row"], "col_count_all", [1, 10, 1, 30], F32, keepdims=1)
    n("Greater", ["row_count", "ZERO32"], "row_has_b", [1, 10, 30, 1], BOOL)
    # col restructured: drop the f32 col_count, mask presence with not_bg directly
    n("Greater", ["col_count_all", "ZERO32"], "col_has_raw", [1, 10, 1, 30], BOOL)
    n("And", ["col_has_raw", "not_bg_ch_b"], "col_has_b", [1, 10, 1, 30], BOOL)

    # ---- bounding box per channel (f16 coordinate branch) ----
    n("Where", ["row_has_b", "ROW30", "BIG"], "row_for_min", [1, 10, 30, 1], F16)
    n("ReduceMin", ["row_for_min"], "rmin", [1, 10, 1, 1], F16, axes=[2, 3], keepdims=1)
    n("Where", ["row_has_b", "ROW30", "NEG"], "row_for_max", [1, 10, 30, 1], F16)
    n("ReduceMax", ["row_for_max"], "rmax", [1, 10, 1, 1], F16, axes=[2, 3], keepdims=1)
    n("Where", ["col_has_b", "COL30", "BIG"], "col_for_min", [1, 10, 1, 30], F16)
    n("ReduceMin", ["col_for_min"], "cmin", [1, 10, 1, 1], F16, axes=[2, 3], keepdims=1)
    n("Where", ["col_has_b", "COL30", "NEG"], "col_for_max", [1, 10, 1, 30], F16)
    n("ReduceMax", ["col_for_max"], "cmax", [1, 10, 1, 1], F16, axes=[2, 3], keepdims=1)
    n("Sub", ["rmax", "rmin"], "rh", [1, 10, 1, 1], F16)
    n("Sub", ["cmax", "cmin"], "cw", [1, 10, 1, 1], F16)
    n("Max", ["rh", "cw"], "extent", [1, 10, 1, 1], F16)
    n("Greater", ["extent", "ZERO16"], "present_b", [1, 10, 1, 1], BOOL)
    n("ReduceMax", ["extent"], "max_extent", [1, 1, 1, 1], F16, axes=[0, 1, 2, 3], keepdims=1)
    n("Mul", ["rh", "HALF"], "rad_r", [1, 10, 1, 1], F16)
    n("Mul", ["cw", "HALF"], "rad_c", [1, 10, 1, 1], F16)
    n("Mul", ["max_extent", "HALF"], "R", [1, 1, 1, 1], F16)

    # ---- rect vs diamond: #cells in the top row of the bbox (f32 count branch) ----
    n("Equal", ["ROW30", "rmin"], "is_top_row_b", [1, 10, 30, 1], BOOL)
    n("Where", ["is_top_row_b", "row_count", "ZERO32"], "top_row_count_img", [1, 10, 30, 1], F32)
    n("ReduceSum", ["top_row_count_img", "axes_hw"], "top_row_count", [1, 10, 1, 1], F32, keepdims=1)
    n("Greater", ["top_row_count", "ONE5_32"], "rect_b", [1, 10, 1, 1], BOOL)
    n("Not", ["rect_b"], "diamond_b", [1, 10, 1, 1], BOOL)

    # ---- 7x7 pattern stamps (f16) ----
    n("Sub", ["ROW7", "R"], "dr", [1, 1, 7, 1], F16)
    n("Sub", ["COL7", "R"], "dc", [1, 1, 1, 7], F16)
    n("Abs", ["dr"], "adr", [1, 1, 7, 1], F16)
    n("Abs", ["dc"], "adc", [1, 1, 1, 7], F16)
    n("Equal", ["adr", "rad_r"], "adr_eq_r", [1, 10, 7, 1], BOOL)
    n("Equal", ["adc", "rad_c"], "adc_eq_c", [1, 10, 1, 7], BOOL)
    n("Equal", ["adr", "ZERO16"], "dr_zero", [1, 1, 7, 1], BOOL)
    n("Equal", ["adc", "ZERO16"], "dc_zero", [1, 1, 1, 7], BOOL)
    n("And", ["adr_eq_r", "adc_eq_c"], "rect_pat_b", [1, 10, 7, 7], BOOL)
    n("And", ["adr_eq_r", "dc_zero"], "diamond_v_b", [1, 10, 7, 7], BOOL)
    n("And", ["dr_zero", "adc_eq_c"], "diamond_h_b", [1, 10, 7, 7], BOOL)
    n("Or", ["diamond_v_b", "diamond_h_b"], "diamond_pat_b", [1, 10, 7, 7], BOOL)
    n("And", ["rect_b", "rect_pat_b"], "rect_mark_b", [1, 10, 7, 7], BOOL)
    n("And", ["diamond_b", "diamond_pat_b"], "diamond_mark_b", [1, 10, 7, 7], BOOL)
    n("Or", ["rect_mark_b", "diamond_mark_b"], "mark_pre_b", [1, 10, 7, 7], BOOL)
    n("And", ["present_b", "mark_pre_b"], "mark_b", [1, 10, 7, 7], BOOL)

    # ---- bg fill of uncovered in-window cells (mark plane u8) ----
    n("Cast", ["mark_b"], "mark_f", [1, 10, 7, 7], U8, to=U8)
    n("ReduceMax", ["mark_f"], "any_mark_f", [1, 1, 7, 7], U8, axes=[1], keepdims=1)
    n("Greater", ["any_mark_f", "ZEROu8"], "any_mark_b", [1, 1, 7, 7], BOOL)
    n("Not", ["any_mark_b"], "no_mark_b", [1, 1, 7, 7], BOOL)
    n("LessOrEqual", ["ROW7", "max_extent"], "row_inside_b", [1, 1, 7, 1], BOOL)
    n("LessOrEqual", ["COL7", "max_extent"], "col_inside_b", [1, 1, 1, 7], BOOL)
    n("And", ["row_inside_b", "col_inside_b"], "inside_b", [1, 1, 7, 7], BOOL)
    n("And", ["inside_b", "no_mark_b"], "bg_cell_b", [1, 1, 7, 7], BOOL)
    n("And", ["bg_ch_b", "bg_cell_b"], "bg_fill_b", [1, 10, 7, 7], BOOL)
    n("Or", ["mark_b", "bg_fill_b"], "out7_b", [1, 10, 7, 7], BOOL)

    # ---- pad bool 7x7 -> 30x30 (opset-14 Pad takes bool; no Cast) ----
    n("Pad", ["out7_b", "pads_to_30", "FALSE"], "output", [1, 10, 30, 30], BOOL, mode="constant")

    graph = helper.make_graph(
        nodes, "task308_f16",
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
    onnx.save(m, "/tmp/ng/task308_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task308_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task308.json"))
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
                print("MISMATCH ex", k, "shape", gi.shape, "->", go.shape)
    print(f"onnxruntime exact: {ev - bad}/{ev} evaluable ({len(exs)} total)")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory") if k in r})


if __name__ == "__main__":
    main()

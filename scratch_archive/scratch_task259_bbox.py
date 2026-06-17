"""task259 derive: crop non-1 bbox to top-left, interior 1s -> 0 (opset 14).

Rule (verified 266/266): background color 1; output = tight bounding box of
the non-1 cells with in-box 1s recolored to 0. Grids <= 7x7, bbox <= 3x3.

Net: value plane straight off the FREE `input` via a (1,10,24,1) Conv whose
kernel height crops 30->7 rows (palette weights live on kernel row 0; bg ch1
weighs 0), col-Slice to 7x7. First-lit row/col one-hots (CumSum+Equal) are
used DIRECTLY as dynamic Conv kernels with end-pads 2 — two separable convs
translate the bbox to the top-left 3x3 (target position 0 needs no
correlation). The in-output mask is the first..last fill vectors shifted by
the SAME kernels (bboxes can contain all-bg lines, so fill not lit-count).
Outside the bbox everything is already 0, so vals = vshift + mask, and
Equal(vals, palette [1,99,3..10]) -> bool -> Pad writes `output` free.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

F32 = TensorProto.FLOAT
I64 = TensorProto.INT64
BOOL = TensorProto.BOOL


def build():
    nodes, inits, vinfo = [], [], []
    k = [0]

    def ini(arr, dtype):
        arr = np.asarray(arr, dtype)
        name = f"i{k[0]}"
        k[0] += 1
        tp = F32 if arr.dtype == np.float32 else I64
        inits.append(helper.make_tensor(name, tp, arr.shape,
                                        arr.flatten().tolist()))
        return name

    def n(op, ins, shape, tp=F32, **attrs):
        out = f"t{k[0]}"
        k[0] += 1
        nodes.append(helper.make_node(op, ins, [out], **attrs))
        vinfo.append(helper.make_tensor_value_info(out, tp, shape))
        return out

    one = ini([[[[1.0]]]], np.float32)

    # value plane: kernel height 24 crops rows 30->7; palette on kernel row 0
    wk = np.zeros((1, 10, 24, 1), np.float32)
    wk[0, 2:, 0, 0] = np.arange(2, 10, dtype=np.float32)   # bg(1)->0, c->c
    rows = n("Conv", ["input", ini(wk, np.float32)], [1, 1, 7, 30])
    vraw = n("Slice", [rows, ini([0], np.int64), ini([7], np.int64),
                       ini([3], np.int64)], [1, 1, 7, 7])

    # first-lit one-hot + first..last fill along `axis` (2=rows, 3=cols);
    # fill (not lit-count) because the bbox may contain all-bg lines
    def edge(axis):
        shape = [1, 1, 7, 1] if axis == 2 else [1, 1, 1, 7]
        ax = ini([axis], np.int64)
        mx = n("ReduceMax", [vraw], shape, axes=[5 - axis], keepdims=1)
        b = n("Min", [mx, one], shape)
        cf = n("CumSum", [b, ax], shape)
        cr = n("CumSum", [b, ax], shape, reverse=1)
        e = n("Equal", [cf, one], shape, BOOL)
        ef = n("Cast", [e], shape, to=F32)
        L = n("Mul", [ef, b], shape)
        mf = n("Min", [cf, one], shape)
        mr = n("Min", [cr, one], shape)
        fill = n("Mul", [mf, mr], shape)
        return L, fill

    Lr, fr = edge(2)
    Lc, fc = edge(3)

    # the edge one-hots ARE the shift kernels: translate bbox to top-left 3x3
    vr = n("Conv", [vraw, Lr], [1, 1, 3, 7], pads=[0, 0, 2, 0])
    vc = n("Conv", [vr, Lc], [1, 1, 3, 3], pads=[0, 0, 0, 2])

    # in-output-grid mask = the fills shifted by the same kernels
    mrf = n("Conv", [fr, Lr], [1, 1, 3, 1], pads=[0, 0, 2, 0])
    mcf = n("Conv", [fc, Lc], [1, 1, 1, 3], pads=[0, 0, 0, 2])
    ibs = n("Mul", [mrf, mcf], [1, 1, 3, 3])

    # vals: in-box bg -> 1, color c -> c+1, outside -> 0 (vc already 0 there)
    vals = n("Add", [vc, ibs], [1, 1, 3, 3])
    palx = ini(np.array([1, 99, 3, 4, 5, 6, 7, 8, 9, 10],
                        dtype=np.float32).reshape(1, 10, 1, 1), np.float32)
    eq = n("Equal", [vals, palx], [1, 10, 3, 3], BOOL)
    nodes.append(helper.make_node(
        "Pad", [eq, ini([0, 0, 0, 0, 0, 0, 27, 27], np.int64)], ["output"]))

    graph = helper.make_graph(
        nodes, "task259_bbox",
        [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])],
        initializer=inits, value_info=vinfo)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 7
    return model


def onehot(g):
    x = np.zeros((1, 10, 30, 30), np.float32)
    g = np.asarray(g)
    for r in range(g.shape[0]):
        for c in range(g.shape[1]):
            x[0, g[r, c], r, c] = 1.0
    return x


def main():
    m = build()
    onnx.checker.check_model(m)
    import onnxruntime as ort
    sess = ort.InferenceSession(m.SerializeToString(),
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task259.json"))
    exs = t["train"] + t["test"] + t["arc-gen"]
    bad = [k for k, ex in enumerate(exs) if not np.array_equal(
        sess.run(None, {"input": onehot(ex["input"])})[0] > 0,
        onehot(ex["output"]) > 0)]
    print(f"exact: {len(exs)-len(bad)}/{len(exs)}", bad[:5] if bad else "")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({q: r[q] for q in ("cost", "points", "ready", "params", "memory")
           if q in r})
    onnx.save(m, "/tmp/ng/task259_bbox.onnx")


if __name__ == "__main__":
    main()

"""task131 derive: slide object to separator + trailing 8-line (opset 14).

Rule (verified 266/266 in numpy): one full line of 2s (separator), one 3-object.
Slide the object along the axis perpendicular to the separator until it abuts it;
draw a full grid-line of 8s immediately behind the slid object. Grids are thin
strips <= 18 per side inside the 30x30 canvas.

Net: everything happens on 1-D profiles. Object edges via CumSum+Equal one-hots;
the (signed) shift becomes a one-hot kernel via 1-D correlation of the edge
one-hot against the separator one-hot (dynamic Conv weight); the slide and the
8-line are then single dynamic-kernel Convs. Horizontal and vertical branches
are gated by "exactly one lit column/row of 2s". Final node: ConvTranspose
(1,6,18,18)->(1,10,30,30) with output_padding=[12,12] — writes `output` free.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

F32 = TensorProto.FLOAT
I64 = TensorProto.INT64
BOOL = TensorProto.BOOL


class B:
    def __init__(self):
        self.nodes, self.inits, self.vinfo = [], [], []
        self.k = 0

    def ini(self, arr, dtype):
        arr = np.asarray(arr, dtype)
        name = f"i{self.k}"
        self.k += 1
        tp = F32 if dtype == np.float32 else I64
        self.inits.append(helper.make_tensor(name, tp, arr.shape,
                                             arr.flatten().tolist()))
        return name

    def n(self, op, ins, shape, tp=F32, **attrs):
        out = f"t{self.k}"
        self.k += 1
        self.nodes.append(helper.make_node(op, ins, [out], **attrs))
        self.vinfo.append(helper.make_tensor_value_info(out, tp, shape))
        return out


def build():
    b = B()
    one = b.ini([[[[1.0]]]], np.float32)

    def slice4(src, axes, starts, ends, shape, steps=None):
        ins = [src, b.ini(starts, np.int64), b.ini(ends, np.int64),
               b.ini(axes, np.int64)]
        if steps is not None:
            ins.append(b.ini(steps, np.int64))
        return b.n("Slice", ins, shape)

    # ---- pieces ------------------------------------------------------------
    x2 = slice4("input", [1, 2, 3], [2, 0, 0], [3, 18, 18], [1, 1, 18, 18])
    x3 = slice4("input", [1, 2, 3], [3, 0, 0], [4, 18, 18], [1, 1, 18, 18])

    # in-grid mask = rowocc x colocc (grids are rectangles, anchored top-left)
    co30 = b.n("ReduceMax", ["input"], [1, 1, 1, 30], axes=[1, 2], keepdims=1)
    ro30 = b.n("ReduceMax", ["input"], [1, 1, 30, 1], axes=[1, 3], keepdims=1)
    colocc = slice4(co30, [3], [0], [18], [1, 1, 1, 18])
    rowocc = slice4(ro30, [2], [0], [18], [1, 1, 18, 1])
    G = b.n("Mul", [rowocc, colocc], [1, 1, 18, 18])

    # ---- one axis of machinery (axis=3 -> vertical separator, slide along W)
    def branch(axis):
        # profiles along the slide axis
        vshape = [1, 1, 1, 18] if axis == 3 else [1, 1, 18, 1]
        kshape = [1, 1, 1, 35] if axis == 3 else [1, 1, 35, 1]
        red = [2 if axis == 3 else 3]
        pads2 = [0, 17, 0, 17] if axis == 3 else [17, 0, 17, 0]

        cm2 = b.n("ReduceMax", [x2], vshape, axes=red, keepdims=1)
        om = b.n("ReduceMax", [x3], vshape, axes=red, keepdims=1)
        ncols = b.n("ReduceSum", [cm2], [1, 1, 1, 1], keepdims=1)
        gate_b = b.n("Equal", [ncols, one], [1, 1, 1, 1], BOOL)
        gate = b.n("Cast", [gate_b], [1, 1, 1, 1], to=F32)
        sep = b.n("Mul", [cm2, gate], vshape)

        cf = b.n("CumSum", [om, b.ini([axis], np.int64)], vshape)
        cr = b.n("CumSum", [om, b.ini([axis], np.int64)], vshape, reverse=1)
        eL = b.n("Equal", [cf, one], vshape, BOOL)
        eLf = b.n("Cast", [eL], vshape, to=F32)
        L = b.n("Mul", [eLf, om], vshape)
        eR = b.n("Equal", [cr, one], vshape, BOOL)
        eRf = b.n("Cast", [eR], vshape, to=F32)
        R = b.n("Mul", [eRf, om], vshape)

        def shift_vec(v, by):
            # shift along `axis` by `by` (zeros in), via Pad + Slice
            p = [0, 0, 0, 0, 0, 0, 0, 0]
            lo = 2 if axis == 2 else 3
            if by > 0:
                p[lo] = by
            else:
                p[lo + 4] = -by
            pshape = list(vshape)
            pshape[axis] += abs(by)
            pad = b.n("Pad", [v, b.ini(p, np.int64)], pshape)
            st = 0 if by > 0 else -by
            return slice4(pad, [axis], [st], [st + 18], vshape)

        R1 = shift_vec(R, 1)    # leading-edge anchor, right/down case
        L1 = shift_vec(L, -1)   # leading-edge anchor, left/up case
        R2 = shift_vec(R, 2)    # 8-line anchor, right/down
        L2 = shift_vec(L, -2)   # 8-line anchor, left/up

        # K[d]: one-hot of (edge - sep + 17) -> conv with K shifts x by +s
        def corr(edge):
            return b.n("Conv", [edge, sep], kshape, pads=pads2)

        kR, kL = corr(R1), corr(L1)

        # direction: separator beyond the trailing edge? dr=1 means right/down
        cmf = b.n("Min", [cf, one], vshape)        # cells >= leading edge
        drm = b.n("Mul", [sep, cmf], vshape)
        dr = b.n("ReduceSum", [drm], [1, 1, 1, 1], keepdims=1)
        idr = b.n("Sub", [gate, dr], [1, 1, 1, 1])  # gate-aware (1-dr)

        def kshift(v, by):
            # shift the 35-long kernel along `axis` by `by`
            p = [0, 0, 0, 0, 0, 0, 0, 0]
            lo = 2 if axis == 2 else 3
            if by > 0:
                p[lo] = by
            else:
                p[lo + 4] = -by
            pshape = list(kshape)
            pshape[axis] += abs(by)
            pad = b.n("Pad", [v, b.ini(p, np.int64)], pshape)
            st = 0 if by > 0 else -by
            return slice4(pad, [axis], [st], [st + 35], kshape)

        def mix(a, c, wa, wc):
            m1 = b.n("Mul", [a, wa], kshape)
            m2 = b.n("Mul", [c, wc], kshape)
            return b.n("Add", [m1, m2], kshape)

        three = b.ini([[[[3.0]]]], np.float32)
        eight = b.ini([[[[8.0]]]], np.float32)
        dr3 = b.n("Mul", [dr, three], [1, 1, 1, 1])
        idr3 = b.n("Mul", [idr, three], [1, 1, 1, 1])
        dr8 = b.n("Mul", [dr, eight], [1, 1, 1, 1])
        idr8 = b.n("Mul", [idr, eight], [1, 1, 1, 1])
        kObj3 = mix(kR, kL, dr3, idr3)                  # slides + paints 3s
        kLine8 = mix(kshift(kR, 1), kshift(kL, -1), dr8, idr8)  # 8-line kernel

        sh3 = b.n("Conv", [x3, kObj3], [1, 1, 18, 18], pads=pads2)
        bm1 = b.n("Mul", [L, dr], vshape)
        bm2 = b.n("Mul", [R, idr], vshape)
        base = b.n("Add", [bm1, bm2], vshape)
        line8 = b.n("Conv", [base, kLine8], vshape, pads=pads2)
        return sh3, line8

    sh3h, lineh8 = branch(3)   # lineh8: (1,1,1,18) col profile of 8s
    sh3v, linev8 = branch(2)   # linev8: (1,1,18,1) row profile of 8s

    # vals = G + x2 + 3*obj + 8*line. G + both lines fuse into ONE MatMul of
    # stacked profiles (sum of two outer products); cell values are then
    # zero=1, sep=2, obj=4, line=9 — matched by a custom expected-value palette.
    v1 = b.n("Add", [colocc, lineh8], [1, 1, 1, 18])
    A = b.n("Concat", [rowocc, linev8], [1, 1, 18, 2], axis=3)
    Bm = b.n("Concat", [v1, colocc], [1, 1, 2, 18], axis=2)
    v4 = b.n("MatMul", [A, Bm], [1, 1, 18, 18])
    v5 = b.n("Add", [sh3h, sh3v], [1, 1, 18, 18])
    v6 = b.n("Add", [v4, v5], [1, 1, 18, 18])
    v7 = b.n("Add", [v6, x2], [1, 1, 18, 18])
    palx = b.ini(np.array([1, 99, 2, 4, 99, 99, 99, 99, 9, 99],
                          dtype=np.float32).reshape(1, 10, 1, 1), np.float32)
    eq = b.n("Equal", [v7, palx], [1, 10, 18, 18], BOOL)
    b.nodes.append(helper.make_node(
        "Pad", [eq, b.ini([0, 0, 0, 0, 0, 0, 12, 12], np.int64)], ["output"]))

    graph = helper.make_graph(
        b.nodes, "task131_slide",
        [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])],
        initializer=b.inits, value_info=b.vinfo)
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
    onnx.save(m, "/tmp/ng/task131_slide.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task131_slide.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task131.json"))
    exs = t["train"] + t["test"] + t["arc-gen"]
    bad = []
    for k, ex in enumerate(exs):
        y = sess.run(None, {"input": onehot(ex["input"])})[0]
        if not np.array_equal(y > 0, onehot(ex["output"]) > 0):
            bad.append(k)
    print(f"onnxruntime exact: {len(exs)-len(bad)}/{len(exs)}",
          ("bad: " + str(bad[:8])) if bad else "")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory")
           if k in r})


if __name__ == "__main__":
    main()

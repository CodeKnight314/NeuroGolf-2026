"""task110 derive: periodic-tile hole fill via self-correlation (opset 14).

Rule: output is a perfect (h,w)-periodic tiling; input has 0-holes; (h,w) is
the lex-smallest consistent period (h 2..9, w 2..29). Verified (266/266):
row/col periods DECOUPLE on this data — h* = min h with zero same-column
conflicts at all lags that are multiples of h; w* likewise on columns.

Net (f32, ~43K vs 100,347 before):
1. Conflicts via SELF-WEIGHTED CONV: Conv(input, W=input, pads=[29,0,29,0])
   gives per-channel match counts for ALL row lags in one (1,1,59,1) tensor
   (both args read the free input). conflict_s = nz autocorr + ch0 autocorr
   - full autocorr (pairs of nonzero, different color).
2. rowbad_h = MatMul with a multiples-of-h indicator matrix; consistent =
   Equal(.,0); first-true one-hot via CumSum (lex-min selection).
3. Lattice kernel Lrow = MatMul(LUT (59,8), pick_h) — ones at multiples of
   h*; fill = two separable Convs (values and counts), class color =
   Div(masked value-sum, count-sum). Masks = free row/col occupancy (the
   periodic fill would light out-of-grid cells otherwise).
4. Equal(color, [99,1..9]) writes the bool `output` DIRECTLY (free node);
   masked 0 outside the grid matches nothing; outputs contain no 0 cells.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

F32 = TensorProto.FLOAT
I64 = TensorProto.INT64
BOOL = TensorProto.BOOL

HS = list(range(2, 10))     # 8 row periods
WS = list(range(2, 30))     # 28 col periods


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
    zero = ini([[[[0.0]]]], np.float32)

    # planes
    wsel = np.ones((1, 10, 1, 1), np.float32); wsel[0, 0] = 0.0
    nz = n("Conv", ["input", ini(wsel, np.float32)], [1, 1, 30, 30])
    pal = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), np.float32)
    v = n("Conv", ["input", pal], [1, 1, 30, 30])
    x0 = n("Slice", ["input", ini([0], np.int64), ini([1], np.int64),
                     ini([1], np.int64)], [1, 1, 30, 30])

    # per-axis conflict spectrum + lex-min consistent period -> lattice kernel
    def axis_branch(axis, cands):
        pads = [29, 0, 29, 0] if axis == 2 else [0, 29, 0, 29]
        cshape = [1, 1, 59, 1] if axis == 2 else [1, 1, 1, 59]
        kshape = [1, 1, 29, 1] if axis == 2 else [1, 1, 1, 29]
        pshape = [1, 1, len(cands), 1] if axis == 2 else [1, 1, 1, len(cands)]
        o = n("Conv", [nz, nz], cshape, pads=pads)
        m = n("Conv", ["input", "input"], cshape, pads=pads)
        c0 = n("Conv", [x0, x0], cshape, pads=pads)
        a1 = n("Add", [o, c0], cshape)
        conf = n("Sub", [a1, m], cshape)
        cpos = n("Slice", [conf, ini([30], np.int64), ini([59], np.int64),
                           ini([axis], np.int64)], kshape)
        # bad[p] = sum of conflicts at lags that are multiples of p
        M = np.zeros((len(cands), 29), np.float32)
        for i, p in enumerate(cands):
            M[i, [s - 1 for s in range(p, 30, p)]] = 1.0
        if axis == 2:
            bad = n("MatMul", [ini(M, np.float32), cpos], pshape)
        else:
            bad = n("MatMul", [cpos, ini(M.T.copy(), np.float32)], pshape)
        ok = n("Equal", [bad, zero], pshape, BOOL)
        okf = n("Cast", [ok], pshape, to=F32)
        cum = n("CumSum", [okf, ini([axis], np.int64)], pshape)
        e = n("Equal", [cum, one], pshape, BOOL)
        ef = n("Cast", [e], pshape, to=F32)
        pick = n("Mul", [ef, okf], pshape)
        # lattice vector: ones at lags == 0 mod p* (lag 0 at index 29)
        L = np.zeros((len(cands), 59), np.float32)
        for i, p in enumerate(cands):
            L[i, [29 + d for d in range(-29, 30) if d % p == 0]] = 1.0
        lshape = [1, 1, 59, 1] if axis == 2 else [1, 1, 1, 59]
        if axis == 2:
            lat = n("MatMul", [ini(L.T.copy(), np.float32), pick], lshape)
        else:
            lat = n("MatMul", [pick, ini(L, np.float32)], lshape)
        return lat

    Lrow = axis_branch(2, HS)
    Lcol = axis_branch(3, WS)

    # separable lattice fill: value sums and count sums per class
    vr = n("Conv", [v, Lrow], [1, 1, 30, 30], pads=[29, 0, 29, 0])
    vrc = n("Conv", [vr, Lcol], [1, 1, 30, 30], pads=[0, 29, 0, 29])
    nr = n("Conv", [nz, Lrow], [1, 1, 30, 30], pads=[29, 0, 29, 0])
    nrc = n("Conv", [nr, Lcol], [1, 1, 30, 30], pads=[0, 29, 0, 29])

    # mask the value path to the grid (free occupancy vectors), then divide
    rowocc = n("ReduceMax", ["input"], [1, 1, 30, 1], axes=[1, 3], keepdims=1)
    colocc = n("ReduceMax", ["input"], [1, 1, 1, 30], axes=[1, 2], keepdims=1)
    vm = n("Mul", [vrc, rowocc], [1, 1, 30, 30])
    vm2 = n("Mul", [vm, colocc], [1, 1, 30, 30])
    color = n("Div", [vm2, nrc], [1, 1, 30, 30])

    palx = ini(np.array([99] + list(range(1, 10)), dtype=np.float32)
               .reshape(1, 10, 1, 1), np.float32)
    nodes.append(helper.make_node("Equal", [color, palx], ["output"]))

    graph = helper.make_graph(
        nodes, "task110_tile",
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
    t = json.load(open("neurogolf-2026/task110.json"))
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
    onnx.save(m, "/tmp/ng/task110_tile.onnx")


if __name__ == "__main__":
    main()

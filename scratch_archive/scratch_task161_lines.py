"""task161 derive: rare-color endpoint lines (opset 14).

Rule (verified 266/266): one color marks line endpoints — row r is painted
iff that color sits at (r,0) AND (r,W-1); col c iff at (0,c) AND (H-1,c);
everything else cleared. The color = min cell count among present colors,
ties broken toward the color that actually has endpoint pairs.

Net:
1. Border profiles: first col/row by Slice; LAST col/row by MatMul with a
   dynamic one-hot of the last grid line (reverse-CumSum edge on the free
   occupancy vectors) — handles variable grid sizes (10..20 x 15..25).
   pairs = Mul(first, last) per channel (1,10,30,1).
2. Selection: score = 2*counts + 10000*absent - min(npairs,1), ReduceMin,
   Equal -> rare one-hot; rv = Conv(rare, palette) scalar value.
3. Lines: Conv(pairs, W=rare one-hot) collapses 10 channels to the selected
   color's line profile; scale by rv; broadcast-Max on a 20x25 crop;
   vals = ingrid * (lines + 1); Equal([1..10]) -> bool; Pad.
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
    two = ini([[[[2.0]]]], np.float32)
    big = ini([[[[10000.0]]]], np.float32)
    zero = ini([[[[0.0]]]], np.float32)
    st0, en1 = ini([0], np.int64), ini([1], np.int64)
    ax2, ax3 = ini([2], np.int64), ini([3], np.int64)

    # occupancy + last-line one-hots
    rowocc = n("ReduceMax", ["input"], [1, 1, 30, 1], axes=[1, 3], keepdims=1)
    colocc = n("ReduceMax", ["input"], [1, 1, 1, 30], axes=[1, 2], keepdims=1)

    def last_onehot(occ, axis):
        shape = [1, 1, 30, 1] if axis == 2 else [1, 1, 1, 30]
        cum = n("CumSum", [occ, ax2 if axis == 2 else ax3], shape, reverse=1)
        e = n("Equal", [cum, one], shape, BOOL)
        ef = n("Cast", [e], shape, to=F32)
        return n("Mul", [ef, occ], shape)

    Lc = last_onehot(colocc, 3)                       # last column one-hot
    Lr = last_onehot(rowocc, 2)                       # last row one-hot
    LcM = n("Reshape", [Lc, ini([30, 1], np.int64)], [30, 1])
    LrM = n("Reshape", [Lr, ini([1, 1, 1, 30], np.int64)], [1, 1, 1, 30])

    # per-channel border profiles and endpoint pairs
    firstc = n("Slice", ["input", st0, en1, ax3], [1, 10, 30, 1])
    lastc = n("MatMul", ["input", LcM], [1, 10, 30, 1])
    pairR = n("Mul", [firstc, lastc], [1, 10, 30, 1])
    firstr = n("Slice", ["input", st0, en1, ax2], [1, 10, 1, 30])
    lastr = n("MatMul", [LrM, "input"], [1, 10, 1, 30])
    pairC = n("Mul", [firstr, lastr], [1, 10, 1, 30])

    # rare-color selection: 2*count + big*absent - min(pairs,1), argmin
    counts = n("ReduceSum", ["input", ini([2, 3], np.int64)], [1, 10, 1, 1],
               keepdims=1)
    st1, en10, ax1 = (ini([1], np.int64), ini([10], np.int64),
                      ini([1], np.int64))
    c9 = n("Slice", [counts, st1, en10, ax1], [1, 9, 1, 1])
    z = n("Equal", [c9, zero], [1, 9, 1, 1], BOOL)
    zf = n("Cast", [z], [1, 9, 1, 1], to=F32)
    zb = n("Mul", [zf, big], [1, 9, 1, 1])
    c2 = n("Mul", [c9, two], [1, 9, 1, 1])
    s1 = n("Add", [c2, zb], [1, 9, 1, 1])
    npr = n("ReduceSum", [pairR, ax2], [1, 10, 1, 1], keepdims=1)
    npc = n("ReduceSum", [pairC, ax3], [1, 10, 1, 1], keepdims=1)
    np_ = n("Add", [npr, npc], [1, 10, 1, 1])
    np9 = n("Slice", [np_, st1, en10, ax1], [1, 9, 1, 1])
    np1 = n("Min", [np9, one], [1, 9, 1, 1])
    score = n("Sub", [s1, np1], [1, 9, 1, 1])
    mn = n("ReduceMin", [score], [1, 1, 1, 1], axes=[1], keepdims=1)
    rb = n("Equal", [score, mn], [1, 9, 1, 1], BOOL)
    rf = n("Cast", [rb], [1, 9, 1, 1], to=F32)
    rare10 = n("Pad", [rf, ini([0, 1, 0, 0, 0, 0, 0, 0], np.int64)],
               [1, 10, 1, 1])
    pal = ini(np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1), np.float32)
    rv = n("Conv", [rare10, pal], [1, 1, 1, 1])

    # selected color's line profiles, scaled to its value
    rline = n("Conv", [pairR, rare10], [1, 1, 30, 1])
    cline = n("Conv", [pairC, rare10], [1, 1, 1, 30])
    rlv = n("Mul", [rline, rv], [1, 1, 30, 1])
    clv = n("Mul", [cline, rv], [1, 1, 1, 30])

    # crop to max grid 20x25, assemble values, palette out
    en20, en25 = ini([20], np.int64), ini([25], np.int64)
    rl20 = n("Slice", [rlv, st0, en20, ax2], [1, 1, 20, 1])
    cl25 = n("Slice", [clv, st0, en25, ax3], [1, 1, 1, 25])
    ro20 = n("Slice", [rowocc, st0, en20, ax2], [1, 1, 20, 1])
    co25 = n("Slice", [colocc, st0, en25, ax3], [1, 1, 1, 25])
    lm = n("Max", [rl20, cl25], [1, 1, 20, 25])
    t2 = n("Add", [lm, one], [1, 1, 20, 25])
    ingrid = n("Mul", [ro20, co25], [1, 1, 20, 25])
    vals = n("Mul", [ingrid, t2], [1, 1, 20, 25])
    palx = ini(np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1),
               np.float32)
    eq = n("Equal", [vals, palx], [1, 10, 20, 25], BOOL)
    nodes.append(helper.make_node(
        "Pad", [eq, ini([0, 0, 0, 0, 0, 0, 10, 5], np.int64)], ["output"]))

    graph = helper.make_graph(
        nodes, "task161_lines",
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
    t = json.load(open("neurogolf-2026/task161.json"))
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
    onnx.save(m, "/tmp/ng/task161_lines.onnx")


if __name__ == "__main__":
    main()

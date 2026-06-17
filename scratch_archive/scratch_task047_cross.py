"""task047 derive: two marker crosses, crossings -> 2 (opset 14).

Rule (verified 265/265): 9x9, single 8 and single 7; each paints its full
row+col; cells on both crosses become 2.

Net: profile convs on the FREE input encode BOTH colors per line as a 2-bit
code p = R8 + 2*R7 (kernel (1,10,1,9), ch8 weight 1, ch7 weight 2, stride
kills extra positions). Bits split with Greater/Sub; the whole value plane
is ONE rank-3 MatMul: vals = p_c + R8 (x) (1-C8) + 2 R7 (x) (1-C7)
= on8 + 2*on7 in {0,1,2,3}. Palette [0,99,3,...,2@7,1@8,...] grid-exact.
~225 params, ~1970 B.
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
    opf = ini([[[[1.5]]]], np.float32)

    wr = np.zeros((1, 10, 1, 9), np.float32)
    wr[0, 8] = 1.0
    wr[0, 7] = 2.0
    wc = np.zeros((1, 10, 9, 1), np.float32)
    wc[0, 8] = 1.0
    wc[0, 7] = 2.0

    st0, en9 = ini([0], np.int64), ini([9], np.int64)

    # per-axis 2-bit profile p = R8 + 2*R7, then bit split
    def prof(axis):
        if axis == 2:
            pr30 = n("Conv", ["input", ini(wr, np.float32)], [1, 1, 30, 1],
                     strides=[1, 22])
            shape = [1, 1, 9, 1]
        else:
            pr30 = n("Conv", ["input", ini(wc, np.float32)], [1, 1, 1, 30],
                     strides=[22, 1])
            shape = [1, 1, 1, 9]
        p = n("Slice", [pr30, st0, en9, ini([axis], np.int64)], shape)
        g = n("Greater", [p, opf], shape, BOOL)
        b7 = n("Cast", [g], shape, to=F32)
        b72 = n("Mul", [b7, two], shape)
        b8 = n("Sub", [p, b72], shape)
        return p, b8, b7, b72

    _, R8, R7, _ = prof(2)
    pc, C8, _, C72 = prof(3)

    ones9 = ini(np.ones((1, 1, 9, 1)), np.float32)
    A = n("Concat", [ones9, R8, R7], [1, 1, 9, 3], axis=3)
    b1 = n("Sub", [one, C8], [1, 1, 1, 9])
    b2 = n("Sub", [two, C72], [1, 1, 1, 9])
    B = n("Concat", [pc, b1, b2], [1, 1, 3, 9], axis=2)
    vals = n("MatMul", [A, B], [1, 1, 9, 9])

    palx = ini(np.array([0, 99, 3, 99, 99, 99, 99, 2, 1, 99],
                        dtype=np.float32).reshape(1, 10, 1, 1), np.float32)
    eq = n("Equal", [vals, palx], [1, 10, 9, 9], BOOL)
    nodes.append(helper.make_node(
        "Pad", [eq, ini([0, 0, 0, 0, 0, 0, 21, 21], np.int64)], ["output"]))

    graph = helper.make_graph(
        nodes, "task047_cross",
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
    t = json.load(open("neurogolf-2026/task047.json"))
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
    onnx.save(m, "/tmp/ng/task047_cross.onnx")


if __name__ == "__main__":
    main()

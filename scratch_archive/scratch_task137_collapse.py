"""task137 value-plane collapse (was 31200): a geometric frame/diamond pattern painted in
the single non-zero colour. The frame-detection geometry (adr/adc distance, Div/Floor/frac/
Less) is kept VERBATIM; only the output tail is collapsed.

Original tail (opset 10):
  sel = Where(frameb, colorOH, e0vec)   # [1,10,30,30] f16 = 18000B  (frame->colour, else col0)
  output = Where(ingrid, sel, zeroS)    # out-of-grid -> all zero
The 18000B 10-channel one-hot `sel` is the whole cost. Collapse to a single u8 value plane:
  c     = frame colour value = ReduceSum(colorOH * [0..9])           # [1,1,1,1]
  inner = Where(frameb, c, 0)           # [1,1,30,30] u8  frame->c, non-frame->0(=colour0)
  vsent = Where(ingrid, inner, 99)      # out-of-grid -> sentinel 99 (matches no palette entry)
  output= Equal(vsent, [0,1,..,9])      # [1,10,30,30]  channel0<-0 (bg), channel c<-c, 99->none
nzmask zeros colour0 so colorOH is the single frame colour; e0vec=col0 so non-frame in-grid is
background (vsent 0 -> channel 0); zeroS means out-of-grid is all-zero (vsent 99 -> no match).
Byte-identical (verified on all examples). u8 Equal needs opset>=11; ReduceSum/ReduceMax keep
axes-as-attribute through opset 12, so bump 10->11 (all existing nodes unchanged).
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

F16 = TensorProto.FLOAT16
U8 = TensorProto.UINT8
BOOL = TensorProto.BOOL


def build():
    m = onnx.load("work/best/task137.onnx")
    g = m.graph
    # drop the two trailing Where nodes (sel, output)
    keep = [n for n in g.node if n.output[0] not in ("sel", "output")]
    assert len(keep) == len(g.node) - 2, (len(keep), len(g.node))
    # keep value_info except the removed `sel`
    vinfo = [v for v in g.value_info if v.name != "sel"]

    inits = list(g.initializer)
    inits.append(helper.make_tensor("idx10", F16, [1, 10, 1, 1],
                                    np.arange(0, 10, dtype=np.float16).tolist()))
    inits.append(helper.make_tensor("pal_u8", U8, [1, 10, 1, 1],
                                    np.arange(0, 10, dtype=np.uint8).tolist()))
    inits.append(helper.make_tensor("zero_u8", U8, [], [0]))
    inits.append(helper.make_tensor("sent99", U8, [], [99]))

    def vi(name, tp, shape):
        vinfo.append(helper.make_tensor_value_info(name, tp, shape))

    nodes = keep
    nodes.append(helper.make_node("Mul", ["colorOH", "idx10"], ["cidx"]))
    vi("cidx", F16, [1, 10, 1, 1])
    nodes.append(helper.make_node("ReduceSum", ["cidx"], ["cval"], axes=[1], keepdims=1))
    vi("cval", F16, [1, 1, 1, 1])
    nodes.append(helper.make_node("Cast", ["cval"], ["c_u8"], to=U8))
    vi("c_u8", U8, [1, 1, 1, 1])
    nodes.append(helper.make_node("Where", ["frameb", "c_u8", "zero_u8"], ["inner"]))
    vi("inner", U8, [1, 1, 30, 30])
    nodes.append(helper.make_node("Where", ["ingrid", "inner", "sent99"], ["vsent"]))
    vi("vsent", U8, [1, 1, 30, 30])
    nodes.append(helper.make_node("Equal", ["vsent", "pal_u8"], ["output"]))

    ng = helper.make_graph(nodes, "task137_collapse", g.input,
                           [helper.make_tensor_value_info("output", BOOL, [1, 10, 30, 30])],
                           initializer=inits, value_info=vinfo)
    model = helper.make_model(ng, opset_imports=[helper.make_opsetid("", 11)])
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
    onnx.save(m, "/tmp/ng/task137_collapse.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task137_collapse.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task137.json"))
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

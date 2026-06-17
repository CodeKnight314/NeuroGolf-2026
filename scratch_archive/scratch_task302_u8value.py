"""task302 u8 VALUE-CHAIN golf (was 7622).

12x12 enclosed-hole fill + recolor net. `five32`=Slice(input) f32 (input-coupling, stays f32);
`five`=Cast->f16 feeds CumSum/ReduceSum (NO u8 kernel -> five STAYS f16); `hole`=Cast(holeb->f16)
feeds Conv cnt (NO u8 kernel -> hole STAYS f16). Both also feed the VALUE arithmetic only via Mul,
so add u8 entry casts five_u8=Cast(five->u8), hole_u8=Cast(holeb->u8) and flip the 10-tensor value
chain to u8: v5,v6,fill8,fill7,nf8,h2,dil8,c5f,c2f,outval.

range_probe: every value tensor int in [0,8] -> u8-safe. The additive color encoding
outval = v5 + v6 + fill7 + 2*fill8 in {0,5,6,7,8} has mutually-exclusive terms (a cell is colored
XOR enclosed-bg) -> all partial sums <=8, no u8 overflow.

Ops: c5f/c2f Cast to=10->2 (u8); dil8=MaxPool(c5f) u8 (u8 MaxPool OK); Mul/Sub u8 (opset14 OK);
the float-only 5-input Sum(v5,v6,fill7,fill8,fill8) -> 4 u8 Adds; drop outU Cast (outval IS u8);
Pad takes outval directly (p99 sentinel + pal10 already u8). Remove now-unused f16 consts c5/c6/one.
Save 1296B (7622->6326, +~0.186). Morphology byte-identical; hidden-safe (dtype-only replica).
"""
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

U8 = TensorProto.UINT8
SHP = [1, 1, 12, 12]
U8VAL = ["v5", "v6", "fill8", "fill7", "nf8", "h2", "dil8", "c5f", "c2f", "outval",
         "five_u8", "hole_u8", "sa", "sb", "sc"]


def build():
    m = onnx.load("work/best/task302.onnx")
    g = m.graph
    assert any(op.domain in ("", "ai.onnx") and op.version >= 14 for op in m.opset_import), "need opset>=14"

    # new u8 consts; drop now-unused f16 consts c5/c6/one
    g.initializer.extend([
        numpy_helper.from_array(np.array(5, np.uint8), "c5_u8"),
        numpy_helper.from_array(np.array(6, np.uint8), "c6_u8"),
        numpy_helper.from_array(np.array(1, np.uint8), "one_u8"),
    ])
    keep_inits = [it for it in g.initializer if it.name not in ("c5", "c6", "one")]
    g.ClearField("initializer")
    g.initializer.extend(keep_inits)

    new = []
    for nd in g.node:
        op, out = nd.op_type, nd.output[0]
        if op == "Cast" and out == "five":           # keep f16 five, add u8 copy
            new.append(nd)
            new.append(helper.make_node("Cast", ["five"], ["five_u8"], to=U8))
        elif op == "And" and out == "holeb":          # add u8 hole right after holeb exists
            new.append(nd)
            new.append(helper.make_node("Cast", ["holeb"], ["hole_u8"], to=U8))
        elif op == "Cast" and out == "c5f":
            new.append(helper.make_node("Cast", list(nd.input), ["c5f"], to=U8))
        elif op == "Cast" and out == "c2f":
            new.append(helper.make_node("Cast", list(nd.input), ["c2f"], to=U8))
        elif op == "Mul" and out == "v5":
            new.append(helper.make_node("Mul", ["five_u8", "c5_u8"], ["v5"]))
        elif op == "Mul" and out == "v6":
            new.append(helper.make_node("Mul", ["hole_u8", "c6_u8"], ["v6"]))
        elif op == "Mul" and out == "fill8":
            new.append(helper.make_node("Mul", ["dil8", "hole_u8"], ["fill8"]))
        elif op == "Mul" and out == "h2":
            new.append(helper.make_node("Mul", ["hole_u8", "c2f"], ["h2"]))
        elif op == "Sub" and out == "nf8":
            new.append(helper.make_node("Sub", ["one_u8", "fill8"], ["nf8"]))
        elif op == "Sum" and out == "outval":         # float-only Sum -> u8 Add chain
            new.append(helper.make_node("Add", ["v5", "v6"], ["sa"]))
            new.append(helper.make_node("Add", ["sa", "fill7"], ["sb"]))
            new.append(helper.make_node("Add", ["sb", "fill8"], ["sc"]))
            new.append(helper.make_node("Add", ["sc", "fill8"], ["outval"]))
        elif op == "Cast" and out == "outU":          # drop: outval is now u8
            continue
        elif op == "Pad" and out == "padded":
            new.append(helper.make_node("Pad", ["outval", "padTo30", "p99"], ["padded"], mode="constant"))
        else:
            new.append(nd)                            # fill7=Mul(h2,nf8) passes through (inputs unchanged)
    g.ClearField("node")
    g.node.extend(new)

    # value_info: retype value chain -> u8; drop outU
    have = {vi.name for vi in g.value_info}
    for vi in g.value_info:
        if vi.name in U8VAL:
            vi.type.tensor_type.elem_type = U8
    for nm in U8VAL:
        if nm not in have:
            g.value_info.append(helper.make_tensor_value_info(nm, U8, SHP))
    keep_vi = [vi for vi in g.value_info if vi.name != "outU"]
    g.ClearField("value_info")
    g.value_info.extend(keep_vi)
    return m


def onehot(grid):
    a = np.asarray(grid); H, W = a.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(min(H, 30)):
        for c in range(min(W, 30)):
            x[0, a[r, c], r, c] = 1.0
    return x


def main():
    m = build()
    onnx.checker.check_model(m)
    os.makedirs("/tmp/ng", exist_ok=True)
    out = "/tmp/ng/task302_u8value.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task302.json"))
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
                print("MISMATCH ex", k, gi.shape, "->", go.shape)
    print(f"onnxruntime exact: {ev - bad}/{ev} ({len(exs)} total)")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory") if k in r})


if __name__ == "__main__":
    main()

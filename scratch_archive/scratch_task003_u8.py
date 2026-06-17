"""task003 u8 golf (was 1190). Binary (colors 0,2) 6x3->9x3 pattern-predict. opset 10 -> 11.

Dominant tensor: out9x3 [1,10,9,3] f16 540B (the one-hot). u8 the WHOLE assembly+mask logic
(one-hot {0,1} + mask {0,1}) -> halve. KEEP f16 ONLY the distance chain: d2/d3=Sub(ch1,exp) in
[-1,1] NEGATIVE, d2sq/d3sq=square, s2/s3=ReduceSum (no u8 kernel) -> all f16; eq2/eq3=Less(s,half)
are BOOL = free decoupling boundary. ch1/r0/r1/r2 are DUAL-USE (f16 exp2/exp3 Sub + u8 o-muls) ->
keep f16 + add u8 sibling. r3 only o-mul -> flip to u8. Consts one/zero/boolmask->u8 (half stays
f16). opset10 Pad(attrs) -> opset11 Pad(data, pads-input, cval-input=0 u8). 263/263 expected.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8
I64 = TensorProto.INT64


def build():
    m = onnx.load("work/best/task003.onnx")
    # bump opset 10 -> 14 (u8 Add/Sub/Mul need >=14). At >=13 ReduceSum axes is an INPUT.
    del m.opset_import[:]
    m.opset_import.extend([helper.make_opsetid("", 14)])
    g = m.graph

    FLIP = {"_pt69_not_P2", "_pt69_not_P3r", "_pt69_r3__h16"}   # Cast(*->f16) -> ->u8
    new = []
    for nd in g.node:
        out = nd.output[0]
        if nd.op_type == "Cast" and out in FLIP:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
            new.append(nd)
            continue
        if out == "_pt69_ch1__h16":     # keep f16 (d2/d3 Sub); add u8 sibling for ch1_9
            new.append(nd)
            new.append(helper.make_node("Cast", ["_pt69_ch1"], ["_pt69_ch1__u8"], to=U8))
            continue
        if out == "_pt69_r0__h16":      # dual-use: keep f16 (exp), add u8
            new.append(nd)
            new.append(helper.make_node("Cast", ["_pt69_r0"], ["_pt69_r0u"], to=U8))
            continue
        if out == "_pt69_r1__h16":
            new.append(nd)
            new.append(helper.make_node("Cast", ["_pt69_r1"], ["_pt69_r1u"], to=U8))
            continue
        if out == "_pt69_r2__h16":
            new.append(nd)
            new.append(helper.make_node("Cast", ["_pt69_r2"], ["_pt69_r2u"], to=U8))
            continue
        if out == "_pt69_o6a":          # Mul(is_P4, r2__h16) -> r2u
            nd.input[:] = ["_pt69_is_P4", "_pt69_r2u"]; new.append(nd); continue
        if out == "_pt69_o6b":          # Mul(nP4, r0__h16) -> r0u
            nd.input[:] = ["_pt69_nP4", "_pt69_r0u"]; new.append(nd); continue
        if out == "_pt69_o7b":          # Mul(nP4, r1__h16) -> r1u
            nd.input[:] = ["_pt69_nP4", "_pt69_r1u"]; new.append(nd); continue
        if out == "_pt69_o8a":          # Mul(is_P3, r2__h16) -> r2u
            nd.input[:] = ["_pt69_is_P3", "_pt69_r2u"]; new.append(nd); continue
        if out == "_pt69_o8b":          # Mul(nP3, r0__h16) -> r0u
            nd.input[:] = ["_pt69_nP3", "_pt69_r0u"]; new.append(nd); continue
        if out == "_pt69_ch1_9":        # Concat(ch1__h16, out6,out7,out8) -> ch1__u8
            nd.input[:] = ["_pt69_ch1__u8", "_pt69_out6", "_pt69_out7", "_pt69_out8"]
            new.append(nd); continue
        if nd.op_type == "ReduceSum":   # opset>=13: axes attr -> input
            new.append(helper.make_node(
                "ReduceSum", [nd.input[0], "_pt69_rs_axes"], [out], keepdims=1))
            continue
        if nd.op_type == "Sum":         # Sum is float-only; 2-input -> u8 Add
            new.append(helper.make_node("Add", list(nd.input), [out]))
            continue
        if nd.op_type == "Pad":         # opset10 attrs -> opset11+ inputs
            new.append(helper.make_node(
                "Pad", ["_pt69_out9x3", "_pt69_pads", "_pt69_cval"], ["output"], mode="constant"))
            continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    # consts -> u8 (one/zero/boolmask); add Pad pads + cval inits
    keep = []
    for ini in g.initializer:
        nm = ini.name
        if nm == "_pt69_one":
            keep.append(helper.make_tensor("_pt69_one", U8, list(ini.dims), [1]))
        elif nm == "_pt69_zero":
            keep.append(helper.make_tensor("_pt69_zero", U8, list(ini.dims), [0]))
        elif nm == "_boolmask_where_zero":
            keep.append(helper.make_tensor("_boolmask_where_zero", U8, [], [0]))
        else:
            keep.append(ini)
    keep.append(helper.make_tensor("_pt69_pads", I64, [8], [0, 0, 0, 0, 0, 0, 21, 27]))
    keep.append(helper.make_tensor("_pt69_cval", U8, [], [0]))
    keep.append(helper.make_tensor("_pt69_rs_axes", I64, [4], [0, 1, 2, 3]))
    g.ClearField("initializer")
    g.initializer.extend(keep)

    u8set = {"_pt69_not_P2", "_pt69_not_P3r", "_pt69_r3__h16", "_pt69_is_P3", "_pt69_is_P4",
             "_pt69_nP4", "_pt69_nP3", "_pt69_o6a", "_pt69_o6b", "_pt69_out6", "_pt69_o7a",
             "_pt69_o7b", "_pt69_out7", "_pt69_o8a", "_pt69_o8b", "_pt69_out8", "_pt69_ch1_9",
             "_pt69_ch0_9", "_pt69_zeros", "_pt69_out9x3"}
    for vi in g.value_info:
        if vi.name in u8set:
            vi.type.tensor_type.elem_type = U8
    for nm, sh in [("_pt69_ch1__u8", [1, 1, 6, 3]), ("_pt69_r0u", [1, 1, 1, 3]),
                   ("_pt69_r1u", [1, 1, 1, 3]), ("_pt69_r2u", [1, 1, 1, 3])]:
        g.value_info.append(helper.make_tensor_value_info(nm, U8, sh))
    for o in g.output:                 # Pad now writes u8 to output (free; >0 threshold OK)
        if o.name == "output":
            o.type.tensor_type.elem_type = U8
    return m


def onehot(grid):
    g = np.asarray(grid)
    H, W = g.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(min(H, 30)):
        for c in range(min(W, 30)):
            x[0, g[r, c], r, c] = 1.0
    return x


def main():
    m = build()
    onnx.checker.check_model(m)
    onnx.save(m, "/tmp/ng/task003_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task003_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task003.json"))
    exs = t["train"] + t["test"] + t.get("arc-gen", [])
    bad = ev = 0
    for k, ex in enumerate(exs):
        gi = np.asarray(ex["input"]); go = np.asarray(ex["output"])
        if max(go.shape) > 30:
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

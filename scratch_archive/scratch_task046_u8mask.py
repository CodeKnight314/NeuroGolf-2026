"""task046 u8 ISLAND-A golf (was 31506). WALL task — dtype-only replica, function-preserving.

Sequence/template matcher in {0,1} one-hot space. The no-u8-kernel LOCKS (Conv, MatMul x4, Abs x6,
ReduceSum, ReduceMin) form an interleaved f16 DISTANCE CORE that stays f16. ONE structurally-{0,1}
sub-block (ISLAND A: the color/Gather/MaxPool/Mul/Sum/Where chain v41..v96) is hidden-safe u8-able
(pure one-hot index logic, small-int by construction on ANY input). Island B (v104/v106-derived output
chain) is DROPPED: it casts MatMul/ReduceSum outputs whose integrality is DATA-dependent -> hidden-risk
on a WALL task, NOT structural.

Net opset is 10 -> u8 Add/Mul/MaxPool need >=14. We version_convert(10->14) (handles Pad attr->input
and ReduceSum axes->input mechanics), fix the 7 Pad cval Constant dtypes (the converter emits them as
f32 on f16 data), then retype Island A to u8:
  - SPLIT input casts v38__h16/v39__h16 -> add v38__u8/v39__u8 (Conv/distance keep f16 copies).
  - Sum(2) v44 -> Add; Sum(5) v96 -> 4 Adds (partial sums small, mutually-exclusive selections).
  - _boolmask_where_zero dual-use -> add _bwz_u8 for Island A Wheres (f16 v102 keeps original).
  - Cast(v96->f16)=v96__hf feeds MatMul v104 (the f16 distance core resumes unchanged).
  - Island A Pads (v63/v70/v82/v89) cval -> u8; core/output Pads (v48/v51/output) cval -> f16.
Verified byte-exact below.
"""
import json, os, sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, version_converter

U8 = TensorProto.UINT8
F16 = TensorProto.FLOAT16
NP = {TensorProto.FLOAT: np.float32, TensorProto.FLOAT16: np.float16, U8: np.uint8}

ISLAND_A = ["v41__h16", "v42", "v43", "v44", "v63", "v64", "v69", "v70", "v71",
            "v76", "v81", "v82", "v83", "v88", "v89", "v90", "v95", "v96"]
U8_TENSORS = set(ISLAND_A)
WHERE_A = {"v69", "v76", "v81", "v88", "v95"}
PAD_U8 = {"v63", "v70", "v82", "v89"}        # island A pads -> u8 data+cval
SHAPE = {                                     # for new value_info
    "v38__u8": [1, 10, 3, 20], "v39__u8": [1, 1, 3, 20],
    "v96_s0": [1, 8, 3, 20], "v96_s1": [1, 8, 3, 20], "v96_s2": [1, 8, 3, 20],
}


def build():
    m = onnx.load("work/best/task046.onnx")
    m = version_converter.convert_version(m, 14)
    g = m.graph

    const_node = {nd.output[0]: nd for nd in g.node if nd.op_type == "Constant"}

    # ---- fix the 7 Pad cval Constant nodes to match each Pad's FINAL data dtype ----
    for nd in g.node:
        if nd.op_type == "Pad" and len(nd.input) >= 3 and nd.input[2] in const_node:
            want = U8 if nd.output[0] in PAD_U8 else F16
            cn = const_node[nd.input[2]]
            for a in cn.attribute:
                if a.name == "value":
                    arr = numpy_helper.to_array(a.t)
                    a.t.CopyFrom(numpy_helper.from_array(arr.astype(NP[want])))

    # ---- _boolmask_where_zero -> u8 copy for island A Wheres ----
    inits = {it.name: it for it in g.initializer}
    bwz = numpy_helper.to_array(inits["_boolmask_where_zero"])
    g.initializer.append(numpy_helper.from_array(bwz.astype(np.uint8), "_bwz_u8"))

    # ---- rewrite nodes ----
    new = []
    for nd in g.node:
        o = nd.output[0]
        if nd.op_type == "Cast" and o == "v38__h16":
            new.append(nd); new.append(helper.make_node("Cast", ["v38"], ["v38__u8"], to=U8)); continue
        if nd.op_type == "Cast" and o == "v39__h16":
            new.append(nd); new.append(helper.make_node("Cast", ["v39"], ["v39__u8"], to=U8)); continue
        if o == "v41__h16":                       # Gather(v38__h16,..) -> v38__u8
            nd.input[0] = "v38__u8"; new.append(nd); continue
        if o == "v43":                            # Mul(v42, v39__h16) -> v39__u8
            nd.input[1] = "v39__u8"; new.append(nd); continue
        if o == "v44":                            # Sum(v41__h16, v43) -> Add
            new.append(helper.make_node("Add", list(nd.input), ["v44"])); continue
        if o == "v96":                            # Sum(5) -> 4 Adds
            a, b, c, d, e = nd.input
            new.append(helper.make_node("Add", [a, b], ["v96_s0"]))
            new.append(helper.make_node("Add", ["v96_s0", c], ["v96_s1"]))
            new.append(helper.make_node("Add", ["v96_s1", d], ["v96_s2"]))
            new.append(helper.make_node("Add", ["v96_s2", e], ["v96"]))
            continue
        if nd.op_type == "Where" and o in WHERE_A:
            nd.input[2] = "_bwz_u8"; new.append(nd); continue
        if o == "v104":                           # MatMul(v96,v103): feed f16 cast of v96
            new.append(helper.make_node("Cast", ["v96"], ["v96__hf"], to=F16))
            nd.input[0] = "v96__hf"; new.append(nd); continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    # ---- value_info dtype updates ----
    for vi in g.value_info:
        if vi.name in U8_TENSORS:
            vi.type.tensor_type.elem_type = U8
    have = {vi.name for vi in g.value_info}
    for nm, shp in SHAPE.items():
        if nm not in have:
            g.value_info.append(helper.make_tensor_value_info(nm, U8, shp))
    if "v96__hf" not in have:
        g.value_info.append(helper.make_tensor_value_info("v96__hf", F16, [1, 8, 3, 20]))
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
    out = "/tmp/ng/task046_u8mask.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task046.json"))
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

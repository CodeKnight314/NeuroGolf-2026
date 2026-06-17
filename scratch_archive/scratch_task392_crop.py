"""task392 golf (was 30794). FIXED 10x10. A template-match (MatMul to v0 templates -> packed idx ->
coordinate arithmetic -> v54 [1,1,10,10] result) then per-color-presence masking, output 10 channels.

LEVER (two function-preserving structural collapses, BYTE-IDENTICAL on all inputs):
(1) v60 = ReduceMax(v36__h16) where v36 = Slice(input)->[1,10,10,10] f32 (4000) + cast f16 (2000) was
    JUST per-channel color presence. ReduceMax over the full one-hot `input` (axes 2,3) gives the same
    [1,10,1,1] (out-of-grid is 0), so read `input` directly and DROP v36 + v36__h16 (-6000).
(2) The output is built as ELEVEN [1,1,30,30] planes (1800 ea): v56=Pad(v54 to 30x30 via zero-Concats
    v8/v9), v59=Pad(v57), and v69..v76 = Mul(v56, scalar_presence). Since the pad value is 0 and the
    masks are [1,1,1,1] scalars, Mul(pad(v54),m) == pad(v54*m). So mask at 10x10 (ch_i = Mul(v54,m_i))
    and Pad the assembled [1,10,10,10] ONCE to [1,10,30,30] -> output. v7 (channel 0) is ALL-ZERO, so
    channel 0 = zeros[1,1,10,10]; out-of-grid stays 0. Drops the 11 big planes (~20000).
Also prune the now-unused [1,1,30,30]/[1,1,*,30] zero constants v7/v8/v9 (-1700 params).
30794 -> ~6800. Not an overfit: ReduceMax-presence and the pad-vs-mask commute identically on all inputs.
"""
import json, os, sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SRC = "work/best/task392.onnx"
F16 = TensorProto.FLOAT16


def build():
    m = onnx.load(SRC)
    g = m.graph
    remove = {"v36", "v36__h16", "v55", "v56", "v58", "v59",
              "v69", "v70", "v71", "v72", "v73", "v74", "v75", "v76"}
    # masks in output-channel order: ch0=zeros, ch1..4 = v54*v61..v64, ch5 = v57, ch6..9 = v54*v65..v68
    mask_for = {"v69": "v61", "v70": "v62", "v71": "v63", "v72": "v64",
                "v73": "v65", "v74": "v66", "v75": "v67", "v76": "v68"}
    new_nodes = []
    for nd in g.node:
        o = nd.output[0]
        if o in remove:
            continue
        if o == "v60":            # old ReduceMax(v36__h16) -> read input directly
            new_nodes.append(helper.make_node("ReduceMax", ["input"], ["v60f"],
                                              axes=[2, 3], keepdims=1))
            new_nodes.append(helper.make_node("Cast", ["v60f"], ["v60"], to=F16))
            continue
        if o == "output":         # old final Concat -> drop, rebuilt below
            continue
        new_nodes.append(nd)
    # rebuilt tail: mask at 10x10 then Pad once
    for outn, mk in mask_for.items():
        new_nodes.append(helper.make_node("Mul", ["v54", mk], [outn]))   # now [1,1,10,10]
    g.initializer.append(numpy_helper.from_array(np.zeros((1, 1, 10, 10), np.float16), "v7_10"))
    new_nodes.append(helper.make_node(
        "Concat", ["v7_10", "v69", "v70", "v71", "v72", "v57", "v73", "v74", "v75", "v76"],
        ["out10"], axis=1))
    new_nodes.append(helper.make_node(
        "Pad", ["out10"], ["output"], mode="constant",
        pads=[0, 0, 0, 0, 0, 0, 20, 20], value=0.0))   # opset-10 Pad: attrs

    del g.node[:]
    g.node.extend(new_nodes)
    # prune now-unused initializers
    used = set()
    for nd in g.node:
        used.update(nd.input)
    keep = [it for it in g.initializer if it.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    del g.value_info[:]
    m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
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
    onnx.checker.check_model(m, full_check=True)
    os.makedirs("/tmp/ng", exist_ok=True)
    out = "/tmp/ng/task392_crop.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task392.json"))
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

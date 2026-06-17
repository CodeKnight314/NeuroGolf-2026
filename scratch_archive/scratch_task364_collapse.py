"""task364 r141 ONE-HOT OUTPUT COLLAPSE -- was 46052 (tree-topology flood recolor).
Tail is: t75(u8 value plane [1,1,20,22]) -> Equal(i58 palette[0..9]) -> t76 bool [1,10,20,22] 4400B
-> Pad(i10=end[10,8]) -> output [1,10,30,30]. The [1,10,20,22] one-hot t76 is a fat 4400B
intermediate. Collapse it: Pad the 1-CHANNEL value plane t75 to [1,1,30,30] with the OUT-OF-GRID
SENTINEL 100 (cval; 100 is NOT in palette i58=[0..9], and is exactly the existing in-grid o.o.g.
sentinel i59), THEN Equal(palette) -> output (FREE). Byte-exact: padded band -> Equal(100,0..9)=
all-false=empty (same as the old bool-Pad value 0), in-grid sentinels already 100. Removes t76
(4400B), adds t75_padded [1,1,30,30] u8 (900B). Save ~3500B. Pure data-movement, dtype-only on the
o.o.g. band -> hidden-set safe (function identical)."""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build():
    m = onnx.load("work/best/task364.onnx")
    g = m.graph
    dt = {1: "f32", 10: "f16", 9: "bool", 2: "u8", 7: "i64", 6: "i32"}

    # locate the Equal(->t76) and Pad(t76->output) nodes
    eq = next(n for n in g.node if n.op_type == "Equal" and n.output[0] == "t76")
    pad = next(n for n in g.node if n.op_type == "Pad" and "t76" in n.input)
    t75, i58 = eq.input[0], eq.input[1]   # value plane (u8), palette
    i10 = pad.input[1]                    # pads init [0,0,0,0,0,0,10,8]
    assert pad.output[0] == "output"

    # cval = 100 (u8 scalar, == existing o.o.g. sentinel, not in palette)
    cval = numpy_helper.from_array(np.array(100, np.uint8), "i_cval100")
    g.initializer.append(cval)

    # remove old eq + pad nodes; we'll re-add Pad(t75)->t75p then Equal(t75p)->output
    keep = [n for n in g.node if n is not eq and n is not pad]
    new_pad = helper.make_node("Pad", [t75, i10, "i_cval100"], ["t75p"], mode="constant")
    new_eq = helper.make_node("Equal", ["t75p", i58], ["output"])
    g.ClearField("node")
    g.node.extend(keep + [new_pad, new_eq])

    # value_info: drop t76, add t75p [1,1,30,30] u8
    vis = [vi for vi in g.value_info if vi.name != "t76"]
    g.ClearField("value_info")
    g.value_info.extend(vis)
    g.value_info.append(helper.make_tensor_value_info("t75p", TensorProto.UINT8, [1, 1, 30, 30]))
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
    onnx.save(m, "/tmp/ng/task364_collapse.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task364_collapse.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task364.json"))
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

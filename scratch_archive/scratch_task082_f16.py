"""task082 f16 dtype golf (was 9716): same construction as work/best/task082.onnx
(fixed-height 6 x W grid, W in 5..15; row-0 colors spread +-1 horizontally, then the
6 output rows are [centers, spread] x 3; background channel = valid - occupied), but
every working plane is f16. All values are tiny ints (one-hots {0,1}, spread sums {0,1,2})
-> f16-exact, byte-identical.

Two cost cuts vs the f32 net:
1. f16: every (1,.,6,15) / (1,9,1,15) plane halves.
2. valid mask cheaper: the original sliced input[:,0:10,0:1,0:15] (600B f32) then
   ReduceSum over channels to get the row-0 occupancy = the per-column in-grid mask.
   Width varies (5..15) so this mask is REQUIRED (it zeroes the bg channel out-of-grid).
   Replace it with ReduceMax(input, axes=[1,2]) -> [1,1,1,30] (120B f32, column
   occupancy = same width mask), cast->slice 0:15->tile. Saves ~720B + one input read.

The two forced-f32 input-coupling tensors are the centers slice (feeds the Conv) and the
ReduceMax column mask; everything downstream is f16.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

F32 = TensorProto.FLOAT
F16 = TensorProto.FLOAT16
I64 = TensorProto.INT64


class B:
    def __init__(self):
        self.nodes, self.inits, self.vinfo = [], [], []

    def ini(self, name, arr, tp):
        arr = np.asarray(arr)
        self.inits.append(helper.make_tensor(name, tp, arr.shape,
                                             arr.flatten().tolist()))
        return name

    def n(self, op, ins, out, shape, tp, **attrs):
        self.nodes.append(helper.make_node(op, ins, [out], **attrs))
        if out != "output":
            self.vinfo.append(helper.make_tensor_value_info(out, tp, shape))
        return out


def build():
    b = B()
    # constants
    b.ini("c_s", [0, 1, 0, 0], I64)          # centers slice starts
    b.ini("c_e", [1, 10, 1, 15], I64)        # centers slice ends (ch 1..9, row0, col0..14)
    b.ini("ax4", [0, 1, 2, 3], I64)
    b.ini("ker", np.tile(np.array([1.0, 0.0, 1.0], np.float16), (9, 1, 1, 1)), F16)  # [9,1,1,3]
    b.ini("vm_s", [0], I64)                   # width-mask slice 0:15 on axis 3
    b.ini("vm_e", [15], I64)
    b.ini("ax3", [3], I64)
    b.ini("tileh", [1, 1, 6, 1], I64)
    b.ini("ax1", [1], I64)                    # ReduceSum axes (opset14: input)
    b.ini("pad", [0, 0, 0, 0, 0, 0, 24, 15], I64)
    b.ini("z", np.float16(0.0), F16)

    # ---- color centers (row 0, channels 1..9) : forced-f32 input slice -> f16 ----
    b.n("Slice", ["input", "c_s", "c_e", "ax4"], "cen32", [1, 9, 1, 15], F32)
    b.n("Cast", ["cen32"], "cen", [1, 9, 1, 15], F16, to=F16)
    # ---- horizontal spread (+-1 neighbours), grouped 1x3 conv ----
    b.n("Conv", ["cen", "ker"], "spr", [1, 9, 1, 15], F16, group=9, pads=[0, 1, 0, 1])
    # ---- assemble 6 rows = [centers, spread] x 3 ----
    b.n("Concat", ["cen", "spr", "cen", "spr", "cen", "spr"], "outc",
        [1, 9, 6, 15], F16, axis=2)
    # ---- width mask via column occupancy : forced-f32 ReduceMax -> f16 ----
    b.n("ReduceMax", ["input"], "cm32", [1, 1, 1, 30], F32, axes=[1, 2], keepdims=1)
    b.n("Cast", ["cm32"], "cm", [1, 1, 1, 30], F16, to=F16)
    b.n("Slice", ["cm", "vm_s", "vm_e", "ax3"], "vrow", [1, 1, 1, 15], F16)
    b.n("Tile", ["vrow", "tileh"], "valid", [1, 1, 6, 15], F16)
    # ---- background channel = valid - occupied ----
    b.n("ReduceSum", ["outc", "ax1"], "occ", [1, 1, 6, 15], F16, keepdims=1)
    b.n("Sub", ["valid", "occ"], "ch0", [1, 1, 6, 15], F16)
    # ---- 10-channel one-hot, pad to 30x30 ----
    b.n("Concat", ["ch0", "outc"], "oi", [1, 10, 6, 15], F16, axis=1)
    b.n("Pad", ["oi", "pad", "z"], "output", [1, 10, 30, 30], F16, mode="constant")

    graph = helper.make_graph(
        b.nodes, "task082_f16",
        [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", F16, [1, 10, 30, 30])],
        initializer=b.inits, value_info=b.vinfo)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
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
    onnx.save(m, "/tmp/ng/task082_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task082_f16.onnx",
                                providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task082.json"))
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
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory")
           if k in r})


if __name__ == "__main__":
    main()

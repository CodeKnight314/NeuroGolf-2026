"""task167 f32->f16 golf -- was 683. Output = Pad(Conv(Gather(bank, idx), W)): the count of
present colors (channels 2/3/4) indexes a CONSTANT bank LUT, then a 1x1 Conv expands to 10 ch.

The Gather->Conv->Pad value path is driven by the CONSTANT `bank` (NOT input values -- only the
integer index depends on input), so it is f16-able independent of the f32 input. All probed values
are {0,1}/ints<=9 -> f16-exact. LOCKS (stay f32, off the value path): colors234=Slice(input)
input-coupling, color_counts=ReduceSum (tiny 12B index-side). RECOVERS f16: bank+W initializers
-> picked=Gather(bank) f16 -> expanded=Conv(picked,W) f16 -> output=Pad free. No casts needed
(Gather/Conv inherit data dtype). f16 has Conv kernel (u8 does not -> f16 not u8). 7/7 expected.
Replica of banked net (dtype-only, byte-exact) -> hidden-set safe.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F16 = TensorProto.FLOAT16
RETYPE_INI = {"bank", "W"}                  # f32 -> f16 const LUT + conv weight
F16_VI = {"picked", "expanded"}


def build():
    m = onnx.load("work/best/task167.onnx")
    g = m.graph
    # NO opset bump: f16 Conv/Gather/Pad work at the original opset (unlike u8 Add/Sub/Mul);
    # bumping would invalidate this net's axes-as-attribute ReduceSum.
    keep = []
    for ini in g.initializer:
        if ini.name in RETYPE_INI:
            arr = numpy_helper.to_array(ini).astype(np.float16)
            keep.append(numpy_helper.from_array(arr, ini.name))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)
    for vi in g.value_info:
        if vi.name in F16_VI:
            vi.type.tensor_type.elem_type = F16
    g.output[0].type.tensor_type.elem_type = F16   # Pad(expanded) inherits f16; output free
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
    onnx.save(m, "/tmp/ng/task167_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task167_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task167.json"))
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

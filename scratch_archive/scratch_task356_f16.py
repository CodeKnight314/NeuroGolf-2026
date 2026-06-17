"""task356 f32->f16 golf -- was 5001. Fill-between net on channel 8: strict prefix-sums
(CumSum left/top, ReduceSum row/col totals) decide if a cell sits between two ch8 cells in its
row/col; boolean assembly -> 10-ch one-hot -> Pad.

All f32 tensors are CumSum/ReduceSum of a {0,1} mask -> integer counts <=5 (range-probed), and the
ONLY comparisons are Cast-to-bool (!=0 tests) -- NO exact-equality on large values -> f16-EXACT and
safe. The CumSum/ReduceSum spine forces f16 (u8 has no CumSum/ReduceSum kernel). ch8_f=Slice(input)
is input-coupling (stays f32, the Slice output) but mask8_b=Cast(ch8_f) still reads it; insert ONE
ch8_h=Cast(ch8_f->f16) feeding the 4 CumSum/ReduceSum + 2 Sub(...,ch8) ops. Retype the 8 derived
planes f16 (halve 400->200). Bool tail (And/Or/Not/Concat/Pad) unchanged. 268/268 expected.
Replica of banked net (dtype-only, byte-exact) -> hidden-set safe.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

F16 = TensorProto.FLOAT16
# nodes (by output) whose ch8_f operand must become f16 ch8_h
REWIRE = {"left_cum_f", "top_cum_f", "row_total_f", "col_total_f", "left_strict_f", "top_strict_f"}
F16_VI = {"left_cum_f", "left_strict_f", "right_strict_f", "top_cum_f", "top_strict_f",
          "bottom_strict_f", "row_total_f", "col_total_f"}


def build():
    m = onnx.load("work/best/task356.onnx")
    g = m.graph
    # PRIOR-TICK FIX: f16 CumSum is rejected at opset 13 in this ORT but works at opset 14
    # (probe-confirmed; grader accepts opset 14). All other ops (Slice/ReduceSum/Pad/Cast/
    # And/Or/Not/Concat) are stable across 13->14. Bump the default-domain opset.
    for op in m.opset_import:
        if op.domain in ("", "ai.onnx"):
            op.version = 14
    new = []
    inserted = False
    for nd in g.node:
        out = nd.output[0]
        if out == "ch8_f":                       # the Slice: keep, then inject the f16 cast
            new.append(nd)
            new.append(helper.make_node("Cast", ["ch8_f"], ["ch8_h"], to=F16))
            inserted = True
            continue
        if out in REWIRE:
            nd.input[:] = ["ch8_h" if x == "ch8_f" else x for x in nd.input]
        new.append(nd)
    assert inserted, "ch8_f Slice not found"
    g.ClearField("node")
    g.node.extend(new)
    for vi in g.value_info:
        if vi.name in F16_VI:
            vi.type.tensor_type.elem_type = F16
    g.value_info.append(helper.make_tensor_value_info("ch8_h", F16, [1, 1, 10, 10]))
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
    onnx.save(m, "/tmp/ng/task356_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task356_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task356.json"))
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

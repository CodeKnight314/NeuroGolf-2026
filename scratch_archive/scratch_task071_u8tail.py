"""task071 u8 VALUE-TAIL + MASK-CHAIN golf (was 16537). WALL task — dtype-only replica,
function-preserving => wall-risk N/A.

Template/shape matcher. The float-locked CORE (6 Conv, 5 Einsum, ArgMax, the f32 correlation
planes t51..t67) stays f32/f16 — those produce ONLY bool selectors (t89, t96) and f32 scores
that feed Less->bool. TWO structurally small-int chains hang off them and convert to u8:

  VALUE TAIL (colors 0..10):
    t100 = Cast(t99) ; t99 = Add(t98,i3=1) ; t98 = Einsum(t44{0,1}, i1[0..9 colors], i2=1)
         => t98 = selected color (int), t99 in [2,10], structural color value.
    t97  = Where(t96, i11=1, i10=0)               -> {0,1} (selector marker color)
    t101 = Where(t89, t100, t97)                  -> color value in [1,10]
    t102 = Pad(t101, i27, default 0)              -> [0,10]
    output = Equal(t102, i18=[1..10] palette)     (pad-0 cells match no color = out-of-grid)

  MASK CHAIN ({0,1}/{0,2} indicators):
    t84 = Cast(t45)  ; t45 = Einsum(i0 crop{0,1}, input one-hot, i0, t44{0,1}, i2=1) => {0,1}
    t85 = Pad(t84,i26 default 0) ; t86=Gather(t85,t82) ; t87=Gather(t86,t83)  (reindex, {0,1})
    t88 = Add(t84,t87)  -> {0,1,2}
    t89 = Greater(t88, i12=0.5)  -> bool   (selector for t101)

range_probe (all u8safe int): t45/t84/t85/t86/t87 in {0,1}, t88 in {0,2}, t97={0,1},
t99/t100 in [2,10], t101 in [1,10], t102 in [0,10]. STRUCTURALLY bounded (one-hot input =>
{0,1} indicators; i1 are colors 0..9; i2=i3=1 integer) => holds on ANY input => hidden-safe.

Conversion (opset 14 already, NO migration):
  retype value_info t84..t88,t97,t100,t101,t102 -> u8;
  flip Cast(t45)->t84 and Cast(t99)->t100 to=UINT8 (f32->u8 of non-neg int = exact);
  consts (all single-use): i10->u8 0, i11->u8 1, i18->u8 [1..10], i12->u8 0 (the integer-
  equivalent threshold: Greater(int t88, 0.5) == Greater(t88, 0)).
  t45 stays f32 (multi-use: feeds Conv t53/t55 + Gather t47/t48). Save 2742B (16537->13795).
"""
import json, os, sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

U8 = TensorProto.UINT8
U8_TENSORS = ["t84", "t85", "t86", "t87", "t88", "t97", "t100", "t101", "t102"]


def build():
    m = onnx.load("work/best/task071.onnx")
    g = m.graph

    # ---- consts -> u8 (all single-use; verified) ----
    repl = {
        "i10": np.array([0], np.uint8),                  # Where t97 false branch
        "i11": np.array([1], np.uint8),                  # Where t97 true branch
        "i12": np.array([0], np.uint8),                  # Greater(t88,0.5) == Greater(t88,0) for int
        "i18": np.arange(1, 11, dtype=np.uint8).reshape(1, 10, 1, 1),   # output Equal palette
    }
    keep = []
    for it in g.initializer:
        if it.name in repl:
            keep.append(numpy_helper.from_array(repl[it.name], it.name))
        else:
            keep.append(it)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    # ---- flip the two source Casts f32->u8 ----
    for nd in g.node:
        if nd.op_type == "Cast" and nd.output[0] in ("t84", "t100"):
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8

    # ---- retype value_info ----
    for vi in g.value_info:
        if vi.name in U8_TENSORS:
            vi.type.tensor_type.elem_type = U8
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
    out = "/tmp/ng/task071_u8tail.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task071.json"))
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

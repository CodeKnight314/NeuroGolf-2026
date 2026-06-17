"""task396 u8 VALUE-PLANE TAIL golf (was 38718). WALL task — dtype-only replica, function-preserving.

The output value plane is a clean structural color tail:
  t241=Cast(t240 bool->f16) {0,1}; t242=Cast(t222 bool->f16) {0,1};
  t245=Mul(t241, t244)  where t244=Reshape(t209) is an integer SCALAR [1,9] (Sub of two ReduceSum
        counts -> structurally integer); so t245 = color-scalar where mask1, else 0  (range [0,9]);
  t246=Add(t245, t242)  range [0,10] (the color value plane);
  output=Equal(t246, palette[1..10]).
All four big (1,1,30,30) planes are structurally small-int (color logic) on ANY input -> hidden-safe u8.

Only the value-plane TAIL is converted. The rest of the net's f16 mass is TopK-/Conv-/Max-/Min-coupled
(t42/t43/t44 feed TopK; t37/t39 are Conv; t46/t214/t21 multi-consumer with unverified range) -> left
f16 (converting them = boundary-cast-heavy + range-risk on a WALL task, not worth it).

Recipe (opset 14 already, NO migration): flip t241/t242 Casts to=UINT8; insert t244u=Cast(t244->u8)
and rewire t245's Mul; retype t245/t246 -> u8; palette i6 -> u8 (single-use). Save ~3600B.
"""
import json, os, sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

U8 = TensorProto.UINT8
VAL_U8 = ["t241", "t242", "t245", "t246"]


def build():
    m = onnx.load("work/best/task396.onnx")
    g = m.graph

    # palette i6 [1..10] -> u8 (single-use: output Equal)
    keep = []
    for it in g.initializer:
        if it.name == "i6":
            a = numpy_helper.to_array(it)
            assert np.all(a == np.round(a)) and a.min() >= 0 and a.max() <= 255, (a.min(), a.max())
            keep.append(numpy_helper.from_array(a.astype(np.uint8), "i6"))
        else:
            keep.append(it)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    new = []
    for nd in g.node:
        o = nd.output[0]
        if nd.op_type == "Cast" and o in ("t241", "t242"):   # bool -> u8 (was f16)
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
            new.append(nd); continue
        if o == "t245":            # Mul(t241, t244): cast scalar t244 -> u8 first
            new.append(helper.make_node("Cast", ["t244"], ["t244u"], to=U8))
            nd.input[1] = "t244u"
            new.append(nd); continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    for vi in g.value_info:
        if vi.name in VAL_U8:
            vi.type.tensor_type.elem_type = U8
    have = {vi.name for vi in g.value_info}
    if "t244u" not in have:
        g.value_info.append(helper.make_tensor_value_info("t244u", U8, [1, 1, 1, 1]))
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
    out = "/tmp/ng/task396_u8tail.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task396.json"))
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

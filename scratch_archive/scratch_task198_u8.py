# task198 targeted u8: convert the VALUE chain t14->t68->t72->output (Where/Less/Equal,
# all u8-safe), leaving the f16 einsum/CumSum count-logic untouched. Function byte-identical.
#   - value source Cast t13->t14: f16 -> u8 (colors 0..9 from Einsum bchw,c->hw)
#   - i6=0.5 Less threshold SPLIT: keep f16 for the two Greaters (t58/t61, einsum results);
#     add u8 copy = 1 for Less(t14,i6)  [Less(color,0.5)==color0  <=>  Less(u8,1)==color0]
#   - i7=3, i8=4 Where fill colors -> u8
#   - i9 = NaN out-sentinel -> u8 255 (Equal(255,palette) all-false => empty, same as NaN)
#   - i1 palette -> u8
# t16/t61 stay f16 (feed Einsum). ~24992 -> ~21.4K (t14/t67/t68/t72 1800->900 each).
import os, sys, json
import numpy as np
import onnx
from onnx import numpy_helper as nh, TensorProto as T

SRC = "work/best/task198.onnx"
OUT = "/tmp/ng/task198_u8.onnx"
U8_TENSORS = ["t14", "t67", "t68", "t72"]


def build():
    m = onnx.load(SRC); g = m.graph
    nodes = {nd.output[0]: nd for nd in g.node}

    # value source Cast t13 -> u8
    nd14 = nodes["t14"]; assert nd14.op_type == "Cast"
    for a in nd14.attribute:
        if a.name == "to":
            assert a.i == 10, a.i
            a.i = 2

    def add_init(name, arr):
        g.initializer.append(nh.from_array(arr, name=name))

    add_init("i6u", np.array([1], np.uint8))     # Less(color_u8, 1) == (color==0)
    add_init("i7u", np.array([3], np.uint8))
    add_init("i8u", np.array([4], np.uint8))
    add_init("i9u", np.array([255], np.uint8))   # out-of-palette empty sentinel
    i1 = nh.to_array(next(it for it in g.initializer if it.name == "i1"))
    add_init("i1u", i1.astype(np.uint8))

    def repoint(node_out, old, new):
        nd = nodes[node_out]
        nd.input[:] = [new if x == old else x for x in nd.input]

    repoint("t15", "i6", "i6u")      # Less(t14, i6)   (Greaters keep f16 i6)
    repoint("t67", "i8", "i8u")      # Where(t66, i8, i7)
    repoint("t67", "i7", "i7u")
    repoint("t72", "i9", "i9u")      # Where(t71, t68, i9)
    repoint("output", "i1", "i1u")   # Equal(t72, i1)

    dead = {"i7", "i8", "i9", "i1"}  # i6 stays (Greaters)
    keep = [it for it in g.initializer if it.name not in dead]
    del g.initializer[:]; g.initializer.extend(keep)

    vmap = {vi.name: vi for vi in g.value_info}
    for nm in U8_TENSORS:
        assert nm in vmap, ("missing vi", nm)
        vmap[nm].type.tensor_type.elem_type = T.UINT8

    onnx.checker.check_model(m)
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
    os.makedirs("/tmp/ng", exist_ok=True)
    onnx.save(m, OUT)
    import onnxruntime as ort
    sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task198.json"))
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

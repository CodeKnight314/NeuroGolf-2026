# task107 targeted golf: (A) u8 the VALUE chain t39->t45->t46->{t65,t91,t116}->t120->output
# (Gather/GatherElements/Where/Equal, all u8-safe; ray-coordinate logic stays f16/bool),
# (B) int64->int32 on the 5 Gather/GatherElements index casts. Function byte-identical:
#   - value source Cast t38: f16 -> u8 (colors 0..9)
#   - i18 Greater threshold 0.5 -> u8 0  (Greater(color,0) == nonzero)
#   - i12=2 splits: keep f16 for the coord Adds, new u8 const for the Where fill (color 2)
#   - i17 = NaN sentinel -> u8 255 (out-of-palette => Equal-> empty, same as NaN)
#   - i5 palette -> u8 [0..9]
# Predicted ~15491 -> ~12.7K (t46/t116/t120 1800->900 each + indices halved).
import os, sys, json
import numpy as np
import onnx
from onnx import numpy_helper as nh, helper, TensorProto as T

SRC = "work/best/task107.onnx"
OUT = "/tmp/ng/task107_u8idx.onnx"

U8_TENSORS = ["t39", "t45", "t46", "t65", "t91", "t116", "t120"]
I32_TENSORS = ["t43", "t44", "t59", "t60", "t64", "t90"]
I64_CAST_OUT = {"t43", "t59", "t60", "t64", "t90"}   # Cast nodes (to=7) to flip -> int32


def build():
    m = onnx.load(SRC)
    g = m.graph
    nodes = {nd.output[0]: nd for nd in g.node}

    # (B) flip int64 index casts -> int32 (to=7 -> to=6)
    for out in I64_CAST_OUT:
        nd = nodes[out]
        assert nd.op_type == "Cast"
        for a in nd.attribute:
            if a.name == "to":
                assert a.i == 7, (out, a.i)
                a.i = 6   # INT32

    # (A) value source: Cast t38 -> u8 (to=10 -> to=2)
    nd39 = nodes["t39"]
    assert nd39.op_type == "Cast"
    for a in nd39.attribute:
        if a.name == "to":
            assert a.i == 10, a.i
            a.i = 2   # UINT8

    # new u8 constants
    def add_init(name, arr):
        g.initializer.append(nh.from_array(arr, name=name))

    add_init("i18u", np.array([0], np.uint8))          # Greater threshold (>0 == nonzero)
    add_init("i12u", np.array([2], np.uint8))          # Where fill color 2
    add_init("i17u", np.array([255], np.uint8))        # out-of-region sentinel (not NaN)
    i5 = nh.to_array(next(it for it in g.initializer if it.name == "i5"))
    add_init("i5u", i5.astype(np.uint8))               # palette [0..9]

    # repoint the value-chain consumers to the u8 constants
    def repoint(node_out, old, new):
        nd = nodes[node_out]
        nd.input[:] = [new if x == old else x for x in nd.input]

    repoint("t66", "i18", "i18u")    # Greater(t65, i18)
    repoint("t92", "i18", "i18u")    # Greater(t91, i18)
    repoint("t116", "i12", "i12u")   # Where(t115, i12, t46)  (Adds keep f16 i12)
    repoint("t120", "i17", "i17u")   # Where(t119, i17, t116)
    repoint("output", "i5", "i5u")   # Equal(t120, i5)

    # drop the now-dead f16 constants (grader counts ALL initializers as params)
    dead = {"i18", "i17", "i5"}      # i12 stays: still used by the coord Adds
    keep = [it for it in g.initializer if it.name not in dead]
    del g.initializer[:]
    g.initializer.extend(keep)

    # patch value_info dtypes IN PLACE (shapes unchanged) -- no re-infer (footgun)
    vmap = {vi.name: vi for vi in g.value_info}
    for nm in U8_TENSORS:
        assert nm in vmap, ("missing vi", nm)
        vmap[nm].type.tensor_type.elem_type = T.UINT8
    for nm in I32_TENSORS:
        assert nm in vmap, ("missing vi", nm)
        vmap[nm].type.tensor_type.elem_type = T.INT32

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
    t = json.load(open("neurogolf-2026/task107.json"))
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

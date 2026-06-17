"""task41 mask-drop golf (was 11769). NON-wall. Rule: per color 1-9, in each row, fill the
horizontal span between that color's leftmost and rightmost occurrence (spans disjoint per row
=> valid one-hot output). 10x10 fixed grid. dtype/structure-preserving surgical rewrite of
work/best/task041.onnx; everything else byte-identical.

LEVER: the net builds filled_1to9_b = range_mask AND has_any_4d (a [1,9,10,10] bool, 900B) to
zero out the spurious col-0 fill that ArgMax(all-zero row)=0 produces for ABSENT (color,row)
pairs. Fold has_any INTO leftmost instead: leftmost_eff = leftmost + (NOT has_any)*100, so an
absent (color,row) gets leftmost=100 > any col(0-9) => ge_left all-false => range empty THERE,
with NO separate has_any AND. Then filled == range_mask everywhere (Concat + filled_u8 Cast
both read range_mask). DROPS the 900B filled_1to9_b + the has_any_4d unsqueeze; ADDS 4 tiny
[1,9,10] i8/bool tensors (~360B). Net ~-540B. has_any-fold is STRUCTURAL (holds any input).

i8 arithmetic (Mul/Add) at opset 17 — self-test verifies the ORT int8 kernel exists.
"""
import json, os, sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

I8 = TensorProto.INT8
SRC = "work/best/task041.onnx"


def build():
    m = onnx.load(SRC)
    g = m.graph

    # new const: 100 as int8
    g.initializer.append(numpy_helper.from_array(np.array([100], np.int8), "ng_c100"))

    # rebuild node list: drop has_any_4d unsqueeze + filled And; insert not_has chain; rewire.
    drop_outputs = {"has_any_4d", "filled_1to9_b"}
    new = []
    for nd in g.node:
        o = nd.output[0]
        if o in drop_outputs:
            continue
        if o == "has_any":                       # after Greater->has_any, add the fold chain
            new.append(nd)
            new.append(helper.make_node("Not", ["has_any"], ["ng_not_has"]))
            new.append(helper.make_node("Cast", ["ng_not_has"], ["ng_not_has_i8"], to=I8))
            new.append(helper.make_node("Mul", ["ng_not_has_i8", "ng_c100"], ["ng_bump"]))
            continue
        if o == "leftmost_4d":                    # Unsqueeze leftmost_adj instead of leftmost_i8
            new.append(helper.make_node("Add", ["leftmost_i8", "ng_bump"], ["ng_leftmost_adj"]))
            nd.input[0] = "ng_leftmost_adj"
            new.append(nd)
            continue
        if o == "filled_u8":                      # Cast(range_mask) instead of Cast(filled_1to9_b)
            nd.input[0] = "range_mask"
            new.append(nd); continue
        if o == "output_10_b":                    # Concat(ch_0_out_b, range_mask)
            for i, x in enumerate(nd.input):
                if x == "filled_1to9_b":
                    nd.input[i] = "range_mask"
            new.append(nd); continue
        new.append(nd)
    g.ClearField("node")
    g.node.extend(new)

    # value_info: drop stale, add new tiny i8/bool [1,9,10]
    drop_vi = {"has_any_4d", "filled_1to9_b"}
    vis = [vi for vi in g.value_info if vi.name not in drop_vi]
    g.ClearField("value_info")
    g.value_info.extend(vis)
    for nm, tp in [("ng_not_has", TensorProto.BOOL), ("ng_not_has_i8", I8),
                   ("ng_bump", I8), ("ng_leftmost_adj", I8)]:
        g.value_info.append(helper.make_tensor_value_info(nm, tp, [1, 9, 10]))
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
    out = "/tmp/ng/task041_maskdrop.onnx"
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task041.json"))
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

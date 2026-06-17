"""task17 head swap (was 33807). ArgMax(input,axis1,keepdims=1)->labels_i64 [1,1,30,30] i64
(7200B) -> Cast u8 -> labels_u8.  For one-hot input, ArgMax color == Einsum(input,[0..9]).
Replace with ng_lab4d = Einsum('nchw,c,a->nahw', input, arange(0..9), ones[1]) -> [1,1,30,30]
f32 (3600B) DIRECTLY (size-1 'a' axis avoids a reshape that would double the f32), then the
EXISTING Cast(->u8) reads it. Drops the 7200B i64 for a 3600B f32 (-3600B). labels_u8 byte-
identical => entire downstream (p5/p6/p7 periodic matcher) preserved. Hidden-safe (dtype/op-
only replica of the color-label head)."""
import json, os, sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F32 = TensorProto.FLOAT
SRC = "work/best/task017.onnx"


def build():
    m = onnx.load(SRC); g = m.graph
    # locate ArgMax(input)->labels_i64 and the Cast that consumes it
    am_out = None
    for nd in g.node:
        if nd.op_type == "ArgMax" and nd.input[0] == "input":
            am_out = nd.output[0]
    assert am_out, "ArgMax(input) not found"
    cast_out = None
    for nd in g.node:
        if nd.op_type == "Cast" and nd.input[0] == am_out:
            cast_out = nd.output[0]
    assert cast_out, "Cast(labels_i64) not found"

    g.initializer.append(numpy_helper.from_array(np.arange(10, dtype=np.float32), "ng_arange"))
    g.initializer.append(numpy_helper.from_array(np.ones((1,), np.float32), "ng_ones1"))

    new = []
    for nd in g.node:
        if nd.output[0] == am_out:            # drop the ArgMax; emit Einsum producing ng_lab4d
            new.append(helper.make_node("Einsum", ["input", "ng_arange", "ng_ones1"],
                                         ["ng_lab4d"], equation="nchw,c,a->nahw"))
            continue
        if nd.output[0] == cast_out:          # rewire the Cast to read ng_lab4d
            nd.input[0] = "ng_lab4d"
            new.append(nd); continue
        new.append(nd)
    g.ClearField("node"); g.node.extend(new)

    vis = [vi for vi in g.value_info if vi.name != am_out]
    g.ClearField("value_info"); g.value_info.extend(vis)
    g.value_info.append(helper.make_tensor_value_info("ng_lab4d", F32, [1, 1, 30, 30]))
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
    out = "/tmp/ng/task017_einsum.onnx"; onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task017.json"))
    exs = t["train"] + t["test"] + t.get("arc-gen", [])
    bad = ev = 0
    for ex in exs:
        gi = np.asarray(ex["input"]); go = np.asarray(ex["output"])
        if max(gi.shape) > 30 or max(go.shape) > 30: continue
        ev += 1
        y = sess.run(None, {"input": onehot(gi)})[0]
        if not np.array_equal(y > 0, onehot(go) > 0): bad += 1
    print(f"onnxruntime exact: {ev-bad}/{ev} ({len(exs)} total)")
    if bad: sys.exit(1)
    sys.path.insert(0, "lab"); import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost","points","ready") if k in r})


if __name__ == "__main__":
    main()

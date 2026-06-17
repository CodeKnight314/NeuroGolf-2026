"""task195 u8 value-tail golf (was 4474). Einsum-cored, value tail u8 via an INSERTED cast.

The shape mask K is Reshape(K6) where K6=Einsum(P,P) (f16, Einsum has NO u8 kernel) so K is
f16-LOCKED. The value plane V9=Mul(K,five16) in {0,5} -> Vp1=Add(+1) {1,6} -> padded=Pad(1800B) ->
Equal(palp1). To u8 the value tail without disturbing the Einsum chain, INSERT Ku8=Cast(K->u8) and
rewire V9=Mul(Ku8,five16u8); then V9/Vp1/padded -> u8. consts five16/one16/palp1 -> u8.
range_probe: V9 0-5, Vp1 1-6, padded 0-6 -> u8-safe. Pure dtype golf -> hidden-correct.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

U8 = TensorProto.UINT8
U8_TENSORS = {"V9", "Vp1", "padded"}


def build():
    m = onnx.load("work/best/task195.onnx")
    g = m.graph
    # insert Ku8 = Cast(K -> u8) right before the V9 Mul, rewire V9's K input
    nodes = list(g.node)
    cast_node = helper.make_node("Cast", ["K"], ["Ku8"], to=U8)
    new_nodes = []
    for nd in nodes:
        if nd.output[0] == "V9":
            new_nodes.append(cast_node)
            nd.input[:] = ["Ku8" if i == "K" else i for i in nd.input]
        new_nodes.append(nd)
    g.ClearField("node"); g.node.extend(new_nodes)
    keep = []
    for ini in g.initializer:
        if ini.name == "five16":
            keep.append(helper.make_tensor("five16", U8, list(ini.dims), [5]))
        elif ini.name == "one16":
            keep.append(helper.make_tensor("one16", U8, list(ini.dims), [1]))
        elif ini.name == "palp1":
            keep.append(helper.make_tensor("palp1", U8, [1, 10, 1, 1], list(range(1, 11))))
        else:
            keep.append(ini)
    g.ClearField("initializer"); g.initializer.extend(keep)
    g.value_info.append(helper.make_tensor_value_info("Ku8", U8, None))
    for vi in g.value_info:
        if vi.name in U8_TENSORS:
            vi.type.tensor_type.elem_type = U8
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
    onnx.save(m, "/tmp/ng/task195_u8.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task195_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task195.json"))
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
    print(f"onnxruntime exact: {ev - bad}/{ev} evaluable ({len(exs)} total)")
    if bad:
        sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory") if k in r})


if __name__ == "__main__":
    main()

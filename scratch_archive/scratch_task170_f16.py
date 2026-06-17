"""task170 f32->f16 golf -- was 61055. 675-node template/distance-matching net (WALL task, but a
byte-exact dtype replica preserves the function so wall-risk does NOT apply). NO F16_BLOCK ops
(no Div/Sqrt/CumSum/etc). range_probe: every tensor is f16-safe -- almost all {0,1}/small ints
<=2048 (f16-EXACT); the only >2048 tensors are 5 squared-distance planes (v501/v667=33489=183^2,
v965/v584/v826) that feed ONLY Less(.,v0) with v0=1e-4, i.e. a "d^2==0" test -> f16 rounds nonzero
squares to >=1 (never <1e-4) and 0 stays exact => byte-exact. All comparisons are decision
boundaries among f16-exact small ints (counts vs 0.5, Conv-counts vs 8.5/15.5/24.5). ArgMax/ReduceMax
inputs are all f16-exact -> identical indices.

CUT: input-coupling HEAD stays f32 = the 27 direct input-readers {v216=Gather(input), v217=
ReduceSum(input), v132..v156=25 Slice(input)} PLUS v218=Sub(v217,v216) (both head). Everything else
float -> f16. Bridge each HEAD tensor that feeds a BODY node with one Cast(->f16) (deduped):
v218_h unlocks the whole main body (v219/Conv v220/v225/v230 + downstream); each slice that feeds
body gets a tiny bridge. v216/v217 feed only v218 -> no bridge. All float inits -> f16. EST -19728B.
Replica (dtype-only, byte-exact) -> hidden-set safe.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F16 = TensorProto.FLOAT16
F32 = TensorProto.FLOAT


def build():
    m = onnx.load("work/best/task170.onnx")
    g = m.graph

    # HEAD = direct input-readers (stay f32), plus v218=Sub(v217,v216) (both head -> stays f32)
    keep_f32 = set()
    for nd in g.node:
        if "input" in list(nd.input):
            for o in nd.output:
                keep_f32.add(o)
    keep_f32.add("v218")  # Sub(v217,v216): both inputs head -> f32; one bridge cheaper than two

    # float initializers -> f16 (no head op consumes a float init, so all are safe to cast)
    keep = []
    for ini in g.initializer:
        if ini.data_type == F32:
            keep.append(numpy_helper.from_array(numpy_helper.to_array(ini).astype(np.float16), ini.name))
        else:
            keep.append(ini)
    g.ClearField("initializer")
    g.initializer.extend(keep)

    # Cast nodes with to=FLOAT producing a BODY tensor must emit f16 -> flip to=10
    for nd in g.node:
        if nd.op_type == "Cast" and not any(o in keep_f32 for o in nd.output):
            for a in nd.attribute:
                if a.name == "to" and a.i == F32:
                    a.i = F16

    # value_info: original f32 dtype map (to know which inputs are float)
    f32_tensors = {vi.name for vi in g.value_info if vi.type.tensor_type.elem_type == F32}
    # bridge: for each keep_f32 tensor feeding a BODY node, one Cast(->f16), rewire
    bridges = {}          # name -> name_h
    new_nodes = []
    # producer of keep_f32 (to insert bridge right after)
    for nd in g.node:
        is_body = not any(o in keep_f32 for o in nd.output)
        if is_body:
            for j, inp in enumerate(list(nd.input)):
                if inp in keep_f32 and inp in f32_tensors:
                    h = bridges.get(inp)
                    if h is None:
                        h = inp + "_h"
                        bridges[inp] = h
                    nd.input[j] = h
        new_nodes.append(nd)
    # insert each bridge Cast right after its producer
    out_nodes = []
    for nd in new_nodes:
        out_nodes.append(nd)
        for o in nd.output:
            if o in bridges:
                out_nodes.append(helper.make_node("Cast", [o], [bridges[o]], to=F16))
    g.ClearField("node")
    g.node.extend(out_nodes)

    # value_info dtypes: all float -> f16 EXCEPT keep_f32; add bridge vi (f16)
    shp = {}
    for vi in g.value_info:
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        shp[vi.name] = dims
        if vi.type.tensor_type.elem_type == F32 and vi.name not in keep_f32:
            vi.type.tensor_type.elem_type = F16
    for src, h in bridges.items():
        g.value_info.append(helper.make_tensor_value_info(h, F16, shp.get(src, [])))

    # output: producer now emits f16 -> declare output f16 (output is FREE; threshold >0 works)
    for o in g.output:
        if o.type.tensor_type.elem_type == F32:
            o.type.tensor_type.elem_type = F16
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
    onnx.save(m, "/tmp/ng/task170_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task170_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task170.json"))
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

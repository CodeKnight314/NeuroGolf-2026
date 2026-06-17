"""Generic WHOLE-NET f32->f16 converter (generalizes scratch_task170_f16.py).

Applies to any net with NO F16_BLOCK ops where every f16-cast tensor is value-safe (range_probe
to confirm: integers <=2048, or >2048 values feeding only robust comparisons like ==0 / vs small
threshold). Keeps the input-coupling HEAD (direct input-readers) f32, casts everything else f16,
bridges HEAD->BODY edges with one Cast each, flips body Casts to=FLOAT->FLOAT16, casts float inits
to f16 (splitting dual-use inits that also feed a head op), declares output f16.

Usage: python3 work/f16_whole.py <tid> [--save /tmp/ng/taskNNN_f16.onnx]
Self-verifies byte-exact over all train+test+arc-gen and prints scorer cost/points/gain.
The byte-exact check is the correctness gate; range-safety is the hidden-set gate (check first).
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F16 = TensorProto.FLOAT16
F32 = TensorProto.FLOAT
BLOCK = {"Div", "Sqrt", "Pow", "Exp", "Log", "Reciprocal", "Floor", "Ceil", "Round",
         "CumSum", "Softmax", "Sigmoid", "Tanh", "Erf", "Mod", "Reduce L2", "ReduceMean"}


def convert(tid, src=None):
    src = src or f"work/best/task{tid}.onnx"
    m = onnx.load(src)
    g = m.graph
    blk = {n.op_type for n in g.node} & BLOCK
    if blk:
        print(f"REFUSE task{tid}: F16_BLOCK ops present {sorted(blk)}")
        return None

    # HEAD = outputs of nodes reading raw 'input' (stay f32)
    keep_f32 = set()
    head_nodes = []
    for nd in g.node:
        if "input" in list(nd.input):
            head_nodes.append(nd)
            for o in nd.output:
                keep_f32.add(o)

    f32_ini = {ini.name: ini for ini in g.initializer if ini.data_type == F32}
    # inits feeding a head node must stay f32
    head_init = set()
    for nd in head_nodes:
        for i in nd.input:
            if i in f32_ini:
                head_init.add(i)
    # which inits feed body nodes
    body_init = set()
    for nd in g.node:
        if nd in head_nodes:
            continue
        for i in nd.input:
            if i in f32_ini:
                body_init.add(i)

    # rebuild initializers: head-only f32; body-only f16; dual-use split (f32 + name_h f16)
    split = {}  # init name -> f16 copy name
    new_ini = []
    for ini in g.initializer:
        if ini.data_type != F32:
            new_ini.append(ini); continue
        fh = ini.name in head_init
        fb = ini.name in body_init
        arr = numpy_helper.to_array(ini)
        if fh and fb:
            new_ini.append(ini)  # keep f32
            hn = ini.name + "_hf"
            split[ini.name] = hn
            new_ini.append(numpy_helper.from_array(arr.astype(np.float16), hn))
        elif fh and not fb:
            new_ini.append(ini)  # f32 only
        else:
            new_ini.append(numpy_helper.from_array(arr.astype(np.float16), ini.name))  # f16
    g.ClearField("initializer")
    g.initializer.extend(new_ini)

    # flip body Cast to=FLOAT -> FLOAT16
    for nd in g.node:
        if nd.op_type == "Cast" and not any(o in keep_f32 for o in nd.output):
            for a in nd.attribute:
                if a.name == "to" and a.i == F32:
                    a.i = F16

    f32_vi = {vi.name for vi in g.value_info if vi.type.tensor_type.elem_type == F32}
    # bridge keep_f32 tensors feeding body; rewire body inputs (keep_f32 floats -> _h, split inits -> _hf)
    bridges = {}
    for nd in g.node:
        is_body = not any(o in keep_f32 for o in nd.output)
        if not is_body:
            continue
        for j, inp in enumerate(list(nd.input)):
            if inp in keep_f32 and inp in f32_vi:
                h = bridges.setdefault(inp, inp + "_h")
                nd.input[j] = h
            elif inp in split:
                nd.input[j] = split[inp]

    out_nodes = []
    for nd in g.node:
        out_nodes.append(nd)
        for o in nd.output:
            if o in bridges:
                out_nodes.append(helper.make_node("Cast", [o], [bridges[o]], to=F16))
    g.ClearField("node")
    g.node.extend(out_nodes)

    shp = {}
    for vi in g.value_info:
        shp[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if vi.type.tensor_type.elem_type == F32 and vi.name not in keep_f32:
            vi.type.tensor_type.elem_type = F16
    for srcn, h in bridges.items():
        g.value_info.append(helper.make_tensor_value_info(h, F16, shp.get(srcn, [])))

    for o in g.output:
        if o.type.tensor_type.elem_type == F32:
            o.type.tensor_type.elem_type = F16
    return m


def onehot(grid):
    a = np.asarray(grid); H, W = a.shape
    x = np.zeros((1, 10, 30, 30), np.float32)
    for r in range(min(H, 30)):
        for c in range(min(W, 30)):
            x[0, a[r, c], r, c] = 1.0
    return x


def main():
    tid = int(sys.argv[1])
    out = "/tmp/ng/task%d_f16.onnx" % tid
    if "--save" in sys.argv:
        out = sys.argv[sys.argv.index("--save") + 1]
    m = convert(tid)
    if m is None:
        sys.exit(2)
    onnx.checker.check_model(m)
    onnx.save(m, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task%d.json" % tid))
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
    print(f"task{tid} byte-exact: {ev - bad}/{ev} evaluable")
    if bad:
        print("  -> MISMATCH, not safe"); sys.exit(1)
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(m, t, run_examples=True)
    print(f"  cost={r.get('cost')} points={r.get('points'):.3f} ready={r.get('ready')} -> {out}")


if __name__ == "__main__":
    main()

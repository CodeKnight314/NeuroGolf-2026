"""task316 f32->f16+u8 golf -- was 3902. Per-column top color -> prefix-rank (Conv prefix-sum) ->
9 rank picks -> 3x3 reassembly -> one-hot -> Pad. All probed values <=9 integer -> f16-exact;
Equal(prefix,Rk) safe (prefix<=9).

LOCK: color_cols_raw=Conv(input) input-coupling f32 (2520B, dominant, untouched). RECOVER:
 (a) f16 rank chain -- color_col_h=Cast(color_col->f16) [cheap 20B, NOT the input plane]; has_col
     Cast to=1->10; prefix=Conv(has_col_f16,prefix_kernel_f16); 9 rank picks=Where(hit,color_col_h,
     zero16); rank vals=ReduceSum; flat/color_3x3 f16. consts prefix_kernel/R1..R9/out_color_ids f16.
 (b) u8 tail -- ZERO is dual-use (Where else-branch + Pad value); rewire the 9 Wheres to a NEW f16
     zero16, freeing ZERO to become u8 for the Pad; onehot_3x3=Cast(onehot_b->u8) (360->90B). output u8.
268/268 expected. Replica (dtype-only) -> hidden-set safe.
"""
import json
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

F16 = TensorProto.FLOAT16
U8 = TensorProto.UINT8
RETYPE_F16_INI = {"prefix_kernel", "out_color_ids",
                  "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9"}
CAST_F16 = {"has_col"}                              # Cast to=1 -> 10
CAST_U8 = {"onehot_3x3"}                            # Cast to=1 -> 2 (bool->u8)
RANKS = [f"rank{i}_picked" for i in range(9)] + [f"rank{i}_val" for i in range(9)]
F16_VI = {"color_col_h", "has_col", "prefix", "flat_1x9", "color_3x3", *RANKS}


def build():
    m = onnx.load("work/best/task316.onnx")
    g = m.graph
    zdims = next(list(i.dims) for i in g.initializer if i.name == "ZERO")
    keep = []
    for ini in g.initializer:
        if ini.name in RETYPE_F16_INI:
            keep.append(numpy_helper.from_array(numpy_helper.to_array(ini).astype(np.float16), ini.name))
        elif ini.name == "ZERO":
            arr = numpy_helper.to_array(ini)
            assert np.all(arr == 0)
            keep.append(helper.make_tensor("ZERO", U8, list(ini.dims), arr.astype(np.uint8).flatten().tolist()))
        else:
            keep.append(ini)
    keep.append(helper.make_tensor("zero16", F16, list(zdims), np.zeros(int(np.prod(zdims)) or 1, np.float16).tolist()))
    g.ClearField("initializer")
    g.initializer.extend(keep)

    new = []
    for nd in g.node:
        out = nd.output[0]
        if nd.op_type == "Cast" and out in CAST_F16:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = F16
        if nd.op_type == "Cast" and out in CAST_U8:
            for a in nd.attribute:
                if a.name == "to":
                    a.i = U8
        if nd.op_type == "Where" and out.startswith("rank"):
            nd.input[:] = [{"color_col": "color_col_h", "ZERO": "zero16"}.get(x, x) for x in nd.input]
        new.append(nd)
        if out == "color_col":
            new.append(helper.make_node("Cast", ["color_col"], ["color_col_h"], to=F16))
    g.ClearField("node")
    g.node.extend(new)

    for vi in g.value_info:
        if vi.name in F16_VI:
            vi.type.tensor_type.elem_type = F16
        elif vi.name == "onehot_3x3":
            vi.type.tensor_type.elem_type = U8
    ccdims = next(list(d.dim_value for d in v.type.tensor_type.shape.dim)
                  for v in g.value_info if v.name == "color_col")
    g.value_info.append(helper.make_tensor_value_info("color_col_h", F16, ccdims))
    g.output[0].type.tensor_type.elem_type = U8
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
    onnx.save(m, "/tmp/ng/task316_f16.onnx")
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task316_f16.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task316.json"))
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

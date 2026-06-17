"""task112: f16->u8 dtype golf on a full-frame (30x30) reflect/translate net.

The net computes a value+1 plane t13=Conv(input, arange[1..10]) f32 (value+1 in-grid, 0
off-grid), then finds a color's row/col via ArgMax (int64 index math), builds gather indices,
and Pads+Gathers+max-Wheres the value plane to project/reflect a color, finally
Equal(t51, palette[1..10]) -> output. ALL the work planes (t14,t42,t43,t45,t46,t47,t49,t51,t17)
hold INTEGER values 0..10, and every op on them is u8-safe (Pad/Gather/Greater/Where-max/Equal/
ReduceMax/ArgMax) -- NO float arithmetic (the index math is separate int64). So convert those
f16 planes to u8: ~8160B saved (24844 -> ~16700, +0.36). Grid is 30x30 (no crop possible).

Edits: the two Cast nodes (t14, t17) f16->u8; constants i1(palette), i10(==color value), i50
(off-grid fill 0) f16->u8. Everything downstream inherits u8. Weights/logic untouched -> byte-exact.
"""
import json, sys
import numpy as np
import onnx
from onnx import TensorProto as TP, numpy_helper

U8, F32, BOOL = TP.UINT8, TP.FLOAT, TP.BOOL
m = onnx.load("work/best/task112.onnx")
g = m.graph
inits = {i.name: i for i in g.initializer}

# 1) flip the two Cast `to` attrs (t14, t17) from f16(10) to u8(2)
for nd in g.node:
    if nd.op_type == "Cast" and nd.output[0] in ("t14", "t17"):
        for a in nd.attribute:
            if a.name == "to":
                a.i = U8

# 2) recolor the 3 f16 constants to u8 (integer values, exact)
def swap_u8(name, arr):
    g.initializer.remove(inits[name])
    g.initializer.append(numpy_helper.from_array(arr.astype(np.uint8), name))
swap_u8("i1", numpy_helper.to_array(inits["i1"]))     # palette [1..10] (1,10,1,1)
swap_u8("i10", numpy_helper.to_array(inits["i10"]))   # scalar 4 (== value of the recolored color)
swap_u8("i50", numpy_helper.to_array(inits["i50"]))   # scalar 0 (off-grid fill, below palette)

# 3) value_info: set every integer value plane to u8
U8_PLANES = {
    "t14": (1, 1, 30, 30), "t17": (1, 1, 30, 30),
    "t18": (1, 1, 1, 30), "t19": (1, 1, 30, 1),
    "t42": (1, 1, 30, 31), "t43": (1, 1, 30, 30),
    "t45": (1, 1, 30, 30), "t46": (1, 1, 31, 30),
    "t47": (1, 1, 30, 30), "t49": (1, 1, 30, 30), "t51": (1, 1, 30, 30),
}
keep_vi = [v for v in g.value_info if v.name not in U8_PLANES]
del g.value_info[:]
g.value_info.extend(keep_vi)
for nm, sh in U8_PLANES.items():
    g.value_info.append(onnx.helper.make_tensor_value_info(nm, U8, sh))

onnx.checker.check_model(m)
onnx.save(m, "/tmp/ng/task112_u8.onnx")


def onehot(grid):
    x = np.zeros((1, 10, 30, 30), np.float32)
    gg = np.array(grid); Hh, Ww = gg.shape
    for ch in range(10):
        x[0, ch, :Hh, :Ww] = (gg == ch)
    return x


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/ng/task112_u8.onnx", providers=["CPUExecutionProvider"])
    t = json.load(open("neurogolf-2026/task112.json"))
    bad = tot = 0
    for sp in ("train", "test", "arc-gen"):
        for kk, ex in enumerate(t.get(sp, [])):
            tot += 1
            out = sess.run(None, {"input": onehot(ex["input"])})[0]
            exp = onehot(ex["output"])
            if not (((out.astype(np.float32) > 0.0) == (exp > 0.0)).all()):
                bad += 1
                if bad <= 5:
                    print("MISMATCH", sp, kk)
    print(f"exact {tot-bad}/{tot}")
    sys.path.insert(0, "lab")
    import scorer
    r = scorer.evaluate(onnx.load("/tmp/ng/task112_u8.onnx"), t, run_examples=True)
    print({k: r[k] for k in ("cost", "points", "ready", "params", "memory")})


if __name__ == "__main__":
    main()
